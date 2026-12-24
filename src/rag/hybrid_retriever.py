"""Hybrid retrieval = dense (FAISS) + lexical (BM25) fused with Reciprocal Rank
Fusion (RRF), then re-ranked with a cross-encoder.

RRF is used instead of raw-score blending because dense cosine scores and BM25
scores live on different scales; RRF only needs the *rank* from each retriever.

Access control is applied inside both retrievers (before fusion), so restricted
chunks never enter the candidate pool. `mode` exists for ablation in eval:
dense | bm25 | hybrid (RRF, no rerank) | hybrid_rerank (default).

Two things help the small models along. The search also gets the documents' own words for
what was asked (wording.py). And a rule often goes on in the next passage, which on its own
looks like it has little to do with the question, so `read_on` adds it for the reader.
"""
from __future__ import annotations

from contextlib import nullcontext

from .access import SYSTEM, Principal
from .config import settings
from .index import SearchIndex, get_index
from .reranker import CrossEncoderReranker
from .schemas import Chunk, ScoredChunk
from .wording import search_terms, with_terms

MODES = ("dense", "bm25", "hybrid", "hybrid_rerank")


def reciprocal_rank_fusion(
    dense: list[tuple[Chunk, float]],
    lexical: list[tuple[Chunk, float]],
    k: int,
    top_n: int,
) -> list[Chunk]:
    return [c for c, _ in rrf_scored(dense, lexical, k, top_n)]


def rrf_scored(dense, lexical, k: int, top_n: int) -> list[tuple[Chunk, float]]:
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for results in (dense, lexical):
        for rank, (chunk, _) in enumerate(results):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank + 1)
            by_id[chunk.chunk_id] = chunk
    ranked = sorted(scores, key=lambda cid: scores[cid], reverse=True)[:top_n]
    return [(by_id[cid], scores[cid]) for cid in ranked]


class HybridRetriever:
    def __init__(
        self,
        index: SearchIndex | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.index = index or get_index()
        self.reranker = reranker or CrossEncoderReranker()

    def warm_up(self) -> None:
        """Load both models now. They load on first use otherwise, and the first person to
        ask something waits for it (37 s on a laptop)."""
        found = self.index.dense("customer due diligence", 1, SYSTEM)
        self.reranker.rerank("customer due diligence", [c for c, _ in found], top_k=1)
        self.index.words(SYSTEM)

    def terms(self, question: str, principal: Principal | None = SYSTEM) -> list[str]:
        """What `retrieve` searches for besides the question itself."""
        return search_terms(question, self.index.words(principal))

    def read_on(self, scored: list[ScoredChunk], principal: Principal | None = SYSTEM) -> list[ScoredChunk]:
        """The passages, each of the first `read_next_k` followed by the one that comes after it."""
        after = self.index.following([s.chunk for s in scored[:settings.read_next_k]], principal)
        there = {s.chunk.chunk_id for s in scored}
        out = []
        for s in scored:
            out.append(s)
            following = after.get(s.chunk.chunk_id)
            if following is not None and following.chunk_id not in there:
                out.append(ScoredChunk(following, s.score, {"stage": "read_on"}))
        return out

    def relevance(self, question: str, texts: list[str]) -> list[float]:
        """How well each text answers the question; only the order means anything."""
        return self.reranker.scores(question, texts)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        principal: Principal | None = SYSTEM,
        mode: str = "hybrid_rerank",
        tracer=None,
        terms: list[str] | None = None,
    ) -> list[ScoredChunk]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        top_k = top_k or settings.rerank_top_k
        stage = tracer.stage if tracer else (lambda _n: nullcontext())
        query = with_terms(query, self.terms(query, principal) if terms is None else terms)

        dense, lexical = [], []
        if mode != "bm25":
            with stage("dense"):
                dense = self.index.dense(query, settings.dense_top_k, principal)
        if mode != "dense":
            with stage("lexical"):
                lexical = self.index.lexical(query, settings.bm25_top_k, principal)

        if mode == "dense":
            return [ScoredChunk(c, s, {"stage": "dense"}) for c, s in dense[:top_k]]
        if mode == "bm25":
            return [ScoredChunk(c, s, {"stage": "bm25"}) for c, s in lexical[:top_k]]

        with stage("fusion"):
            fused = rrf_scored(dense, lexical, k=settings.rrf_k, top_n=settings.fusion_top_k)
        if not fused:
            return []
        if mode == "hybrid":
            return [ScoredChunk(c, s, {"stage": "rrf"}) for c, s in fused[:top_k]]

        with stage("rerank"):
            return self.reranker.rerank(query, [c for c, _ in fused], top_k=top_k)
