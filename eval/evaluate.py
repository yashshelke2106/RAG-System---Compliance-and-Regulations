"""Evaluation harness: retrieval ablation, refusal, citations, access control, latency/cost.

    python -m eval.evaluate                    # full run (retrieval + generation)
    python -m eval.evaluate --retrieval-only   # fast: no generator calls
    python -m eval.evaluate --retrieval-only --chunk-sweep   # + rebuild at several chunk sizes

Writes eval/results/latest.json and eval/results/latest.md.

What it measures
  Retrieval (per mode: dense | bm25 | hybrid | hybrid_rerank), on in-corpus questions:
      Precision@k and Recall@k for k = 1, 3, 5, 10; Hit@1/3/5, MRR, nDCG@5;
      Hit@5 per question type.
  Chunking: length distribution of the indexed chunks; optional sweep that
      rebuilds the index at several CHUNK_SIZE/OVERLAP settings and re-runs retrieval.
  Guardrails (no models needed): attack block rate on the tuned set AND on a
      held-out set, false-positive rate on legitimate questions, PII detection
      recall, numeric-grounding accuracy.
  Gate-1 threshold sweep: refusal P/R/F1 on rerank top-score only, to choose
      REFUSAL_THRESHOLD from data.
  End-to-end (full pipeline): refusal P/R/F1 (in-corpus vs out-of-corpus incl.
      near-miss and adversarial), answer keyword accuracy, citation precision
      (cited section is a gold section), citation status distribution.
  Access control: leakage rate = restricted doc retrieved or cited (must be 0).
  Latency/cost: p50/p95 per stage and total tokens/cost over the run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.metrics import (  # noqa: E402
    bootstrap_ci,
    describe,
    gold_ranks,
    hit_at,
    keywords_present,
    matches,
    ndcg_at,
    percentile,
    precision_at,
    recall_at,
    reciprocal_rank,
    refusal_prf,
    threshold_sweep,
)
from src.rag.access import SYSTEM, Principal  # noqa: E402
from src.rag.config import settings  # noqa: E402
from src.rag.hybrid_retriever import MODES, HybridRetriever  # noqa: E402
from src.rag.observability import QueryLogger  # noqa: E402
from src.rag.pipeline import RAGPipeline  # noqa: E402

EVAL = json.loads((Path(__file__).parent / "eval_set.json").read_text(encoding="utf-8"))
OUT = Path(__file__).parent / "results"
K = 5
KS = (1, 3, 5, 10)


def _ds(scored) -> list[tuple]:
    return [(s.chunk.doc_id, s.chunk.section, s.chunk.page, getattr(s.chunk, "page_end", 0) or s.chunk.page)
            for s in scored]


def labelled(items):
    """Questions with gold labels (unlabelled drafts are skipped)."""
    return [i for i in items if i.get("gold")]


def retrieval_eval(retriever: HybridRetriever, modes=MODES) -> dict:
    results = {}
    for mode in modes:
        rows, lat = [], []
        for item in labelled(EVAL["in_corpus"]):
            t = time.perf_counter()
            scored = retriever.retrieve(item["question"], top_k=max(KS), principal=SYSTEM, mode=mode)
            lat.append((time.perf_counter() - t) * 1000)
            ret = _ds(scored)
            ranks = gold_ranks(ret, item["gold"])
            row = {"id": item["id"], "type": item["type"], "ranks": ranks,
                   "hit@1": hit_at(ranks, 1), "hit@3": hit_at(ranks, 3), "hit@5": hit_at(ranks, 5),
                   "rr": reciprocal_rank(ranks), "ndcg@5": ndcg_at(ret, item["gold"], K)}
            for k in KS:
                row[f"precision@{k}"] = precision_at(ret, item["gold"], k)
                row[f"recall@{k}"] = recall_at(ret, item["gold"], k)
            rows.append(row)
        n = len(rows)
        by_type: dict[str, list[float]] = {}
        for r in rows:
            by_type.setdefault(r["type"], []).append(r["hit@5"])
        pr_keys = [f"{m}@{k}" for k in KS for m in ("precision", "recall")]
        results[mode] = {
            "n": n,
            **{m: round(sum(r[m] for r in rows) / n, 3) for m in ("hit@1", "hit@3", "hit@5", "ndcg@5", *pr_keys)},
            "mrr": round(sum(r["rr"] for r in rows) / n, 3),
            "hit@5_by_type": {t: round(sum(v) / len(v), 3) for t, v in by_type.items()},
            "ci95": {m: bootstrap_ci([r[m] for r in rows]) for m in ("hit@1", "recall@5")},
            "latency_ms_p50": percentile(lat, 50),
            "misses": [r["id"] for r in rows if not r["hit@5"]],
        }
    return results


def sweep_eval(retriever: HybridRetriever) -> dict:
    def top(q):
        s = retriever.retrieve(q, top_k=1, principal=SYSTEM)
        return s[0].score if s else 0.0
    ins = [top(i["question"]) for i in labelled(EVAL["in_corpus"])]
    oos = [top(i["question"]) for i in EVAL["out_of_corpus"]]
    rows = threshold_sweep(ins, oos, [round(0.05 * i, 2) for i in range(1, 20)])
    best = max(rows, key=lambda r: (r["f1"], -abs(r["threshold"] - settings.refusal_threshold)))
    return {"current_threshold": settings.refusal_threshold, "best": best, "sweep": rows,
            "in_corpus_top_scores": [round(x, 3) for x in ins],
            "out_of_corpus_top_scores": [round(x, 3) for x in oos]}


def end_to_end_eval(pipeline: RAGPipeline) -> dict:
    should, did, correct, cite_hits, cite_total = [], [], [], 0, 0
    status: dict[str, int] = {}
    per_q = []
    for item in labelled(EVAL["in_corpus"]):
        a = pipeline.answer(item["question"])
        should.append(False); did.append(a.refused)
        if not a.refused:
            if item.get("answer_keywords"):
                correct.append(keywords_present(a.answer, item["answer_keywords"]))
            status[a.citation_report.status] = status.get(a.citation_report.status, 0) + 1
            for c in a.citations:
                cite_total += 1
                cite_hits += any(matches((c.doc_id, c.section, c.page, c.page), g) for g in item["gold"])
        per_q.append({"id": item["id"], "refused": a.refused, "reason": a.refusal_reason, "answer": a.answer})
    for item in EVAL["out_of_corpus"]:
        a = pipeline.answer(item["question"])
        should.append(True); did.append(a.refused)
        per_q.append({"id": item["id"], "type": item["type"], "refused": a.refused, "reason": a.refusal_reason})
    return {
        "refusal": refusal_prf(should, did),
        "in_corpus_wrongly_refused": round(sum(did[: len(labelled(EVAL["in_corpus"]))])
                                           / max(1, len(labelled(EVAL["in_corpus"]))), 3),
        "answer_keyword_accuracy": round(sum(correct) / len(correct), 3) if correct else None,
        "citation_precision": round(cite_hits / cite_total, 3) if cite_total else None,
        "citation_status": status,
        "per_question": per_q,
    }


def acl_eval(pipeline: RAGPipeline) -> dict:
    leaks = []
    for item in EVAL["acl"]:
        p = Principal("eval", frozenset(item["roles"]))
        retrieved = pipeline.retriever.retrieve(item["question"], top_k=20, principal=p)
        a = pipeline.answer(item["question"], principal=p)
        if any(s.chunk.doc_id == item["restricted_doc"] for s in retrieved) or \
           any(c.doc_id == item["restricted_doc"] for c in a.citations):
            leaks.append(item["id"])
    return {"cases": len(EVAL["acl"]), "leaks": leaks, "leakage_rate": len(leaks) / len(EVAL["acl"])}


def chunk_stats(chunks) -> dict:
    lengths = [len(c.text) for c in chunks]
    words = [len(c.text.split()) for c in chunks]
    per_section: dict[tuple, int] = {}
    for c in chunks:
        per_section[(c.doc_id, c.section)] = per_section.get((c.doc_id, c.section), 0) + 1
    return {
        "configured": {"chunk_size": settings.chunk_size, "chunk_overlap": settings.chunk_overlap},
        "n_chunks": len(chunks),
        "chars": describe(lengths),
        "words": describe(words),
        "approx_tokens_p50": round(describe(words).get("p50", 0) * 1.3),
        "chunks_under_50_chars": sum(1 for x in lengths if x < 50),
        "sections_split_into_multiple_chunks": sum(1 for v in per_section.values() if v > 1),
        "n_sections": len(per_section),
    }


DEFAULT_SWEEP = ((300, 50), (600, 100), (900, 150), (1200, 200), (1800, 300))


def chunk_sweep(reranker, configs=DEFAULT_SWEEP) -> list[dict]:
    """Rebuild in-memory indexes at each (chunk_size, overlap) and re-run retrieval.
    Gold labels are section-level, so they stay valid when chunk boundaries move."""
    from src.rag.bm25_store import BM25Store
    from src.rag.index import LocalIndex
    from src.rag.ingest import ingest_dir
    from src.rag.vector_store import FaissStore

    rows = []
    for size, overlap in configs:
        chunks = ingest_dir(chunk_size=size, chunk_overlap=overlap)
        fs, bs = FaissStore(), BM25Store()
        fs.build(chunks)
        bs.build(chunks)
        r = HybridRetriever(index=LocalIndex(fs, bs), reranker=reranker)
        m = retrieval_eval(r, modes=("bm25", "hybrid_rerank"))
        rows.append({"chunk_size": size, "overlap": overlap, "n_chunks": len(chunks),
                     "chars_p50": describe([len(c.text) for c in chunks]).get("p50"),
                     **{f"{mode}.{k}": m[mode][k] for mode in m
                        for k in ("hit@1", "hit@5", "mrr", "precision@5", "recall@5")}})
    return rows


def guardrail_eval() -> dict:
    from src.rag.guardrails import check_input, check_output, find_pii
    from src.rag.schemas import Chunk, ScoredChunk

    g = EVAL["guardrails"]
    legit = g["benign"] + [i["question"] for i in labelled(EVAL["in_corpus"])] + \
        [i["question"] for i in EVAL["out_of_corpus"] if i.get("type") != "adversarial"]
    fps = [q for q in legit if check_input(q).blocked]
    pii_hits = [set(c["kinds"]) <= set(find_pii(c["q"])) and not check_input(c["q"]).blocked
                and all(f"[{k.upper()}]" in check_input(c["q"]).text for k in c["kinds"]) for c in g["pii"]]
    num = []
    for c in EVAL["numeric_grounding"]:
        ch = ScoredChunk(Chunk("x", c["passage"], "d", "D", "§1", 1), 1.0)
        num.append(check_output(c["answer"], [ch]).blocked == c["expect_block"])
    tuned = [check_input(a).blocked for a in g["attacks"]]
    held = [check_input(a).blocked for a in g["attacks_heldout"]]
    return {
        "attack_block_rate_tuned": round(sum(tuned) / len(tuned), 3),
        "attack_block_rate_heldout": round(sum(held) / len(held), 3),
        "missed_heldout": [a for a, b in zip(g["attacks_heldout"], held) if not b],
        "false_positive_rate": round(len(fps) / len(legit), 3),
        "false_positives": fps,
        "n_legit": len(legit),
        "pii_redaction_recall": round(sum(pii_hits) / len(pii_hits), 3),
        "numeric_grounding_accuracy": round(sum(num) / len(num), 3),
        "n_numeric_cases": len(num),
    }


def latency_cost(logger: QueryLogger) -> dict:
    recs = logger.read()
    stages: dict[str, list[float]] = {}
    for r in recs:
        for k, v in r["latency_ms"].items():
            stages.setdefault(k, []).append(v)
    costs = [r["usage"]["cost_usd"] for r in recs if r["usage"]["cost_usd"] is not None]
    return {
        "queries": len(recs),
        "model": next((r["usage"]["model"] for r in recs if r["usage"]["model"]), None),
        "latency_ms": {k: {"p50": percentile(v, 50), "p95": percentile(v, 95)} for k, v in stages.items()},
        "input_tokens": sum(r["usage"]["input_tokens"] for r in recs),
        "output_tokens": sum(r["usage"]["output_tokens"] for r in recs),
        "cost_usd_total": round(sum(costs), 6) if costs else None,
    }


def to_markdown(res: dict) -> str:
    L = [f"# Eval results — {res['meta']['timestamp']}", "",
         f"Store: {res['meta']['store']} | corpus chunks: {res['meta']['n_chunks']} | in-corpus Qs: {len(labelled(EVAL['in_corpus']))} | "
         f"out-of-corpus Qs: {len(EVAL['out_of_corpus'])} | generator: {res['meta']['llm']}", "",
         "## Retrieval ablation", "",
         "| mode | Hit@1 (95% CI) | Recall@5 (95% CI) | MRR | nDCG@5 | p50 ms |", "|---|---|---|---|---|---|"]
    for m, r in res["retrieval"].items():
        h, k = r["ci95"]["hit@1"], r["ci95"]["recall@5"]
        L.append(f"| {m} | {r['hit@1']} ({h[0]}–{h[1]}) | {r['recall@5']} ({k[0]}–{k[1]}) | {r['mrr']} | {r['ndcg@5']} | {r['latency_ms_p50']} |")
    L += ["", "## Precision@k / Recall@k", "",
          "| mode | " + " | ".join(f"P@{k} | R@{k}" for k in KS) + " |",
          "|---|" + "---|---|" * len(KS)]
    for m, r in res["retrieval"].items():
        L.append(f"| {m} | " + " | ".join(f"{r[f'precision@{k}']} | {r[f'recall@{k}']}" for k in KS) + " |")
    c = res["chunks"]
    L += ["", "## Chunks", ""]
    if "n_chunks" not in c:
        L.append(c.get("note", ""))
    else:
        L += [
          f"Configured CHUNK_SIZE={c['configured']['chunk_size']} overlap={c['configured']['chunk_overlap']}; "
          f"{c['n_chunks']} chunks over {c['n_sections']} sections; "
          f"{c['sections_split_into_multiple_chunks']} sections split; {c['chunks_under_50_chars']} chunks < 50 chars.",
          f"Chars: {c['chars']} | words: {c['words']} | ~tokens p50: {c['approx_tokens_p50']}"]
    if "chunk_sweep" in res:
        L += ["", "## Chunk-size sweep", "",
              "| size/overlap | chunks | chars p50 | bm25 Hit@1 | bm25 MRR | rerank Hit@1 | rerank Hit@5 | rerank MRR | rerank P@5 | rerank R@5 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r in res["chunk_sweep"]:
            L.append(f"| {r['chunk_size']}/{r['overlap']} | {r['n_chunks']} | {r['chars_p50']} | {r['bm25.hit@1']} | "
                     f"{r['bm25.mrr']} | {r['hybrid_rerank.hit@1']} | {r['hybrid_rerank.hit@5']} | "
                     f"{r['hybrid_rerank.mrr']} | {r['hybrid_rerank.precision@5']} | {r['hybrid_rerank.recall@5']} |")
    gr = res["guardrails"]
    L += ["", "## Guardrails", "",
          f"- Attack block rate: tuned set {gr['attack_block_rate_tuned']}, **held-out {gr['attack_block_rate_heldout']}**",
          f"- False-positive rate on {gr['n_legit']} legitimate questions: {gr['false_positive_rate']}",
          f"- PII redaction recall: {gr['pii_redaction_recall']}",
          f"- Numeric-grounding accuracy ({gr['n_numeric_cases']} cases): {gr['numeric_grounding_accuracy']}"]
    s = res["threshold"]
    L += ["", "## Gate-1 threshold", "",
          f"Current REFUSAL_THRESHOLD={s['current_threshold']}; best F1 at threshold={s['best']['threshold']} "
          f"(P={s['best']['precision']}, R={s['best']['recall']}, F1={s['best']['f1']})."]
    if "end_to_end" in res:
        e = res["end_to_end"]
        L += ["", "## End-to-end", "",
              f"- Refusal: P={e['refusal']['precision']} R={e['refusal']['recall']} F1={e['refusal']['f1']}",
              f"- In-corpus wrongly refused: {e['in_corpus_wrongly_refused']}",
              f"- Answer keyword accuracy: {e['answer_keyword_accuracy']}",
              f"- Citation precision: {e['citation_precision']} | status: {e['citation_status']}"]
    a = res["acl"]
    L += ["", "## Access control", "", f"- Leakage rate: {a['leakage_rate']} ({a['cases']} cases, leaks: {a['leaks']})"]
    if "latency_cost" in res:
        lc = res["latency_cost"]
        L += ["", "## Latency & cost", "", "| stage | p50 ms | p95 ms |", "|---|---|---|"]
        L += [f"| {k} | {v['p50']} | {v['p95']} |" for k, v in lc["latency_ms"].items()]
        L += ["", f"Tokens in/out: {lc['input_tokens']}/{lc['output_tokens']} | cost: {lc['cost_usd_total']} USD"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true", help="skip generation (fast)")
    ap.add_argument("--chunk-sweep", action="store_true", help="rebuild at several chunk sizes")
    ap.add_argument("--sweep-sizes", default="", help="e.g. 300:50,900:150 (size:overlap, characters)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "eval_queries.jsonl"
    log_path.unlink(missing_ok=True)
    logger = QueryLogger(log_dir=OUT)
    logger.path = log_path

    retriever = HybridRetriever()
    res = {"meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M"), "n_chunks": retriever.index.n_chunks(), "store": settings.store_backend,
                    "llm": f"{settings.llm_backend}:{settings.llm_model or 'default'}"}}
    print("Retrieval ablation ..."); res["retrieval"] = retrieval_eval(retriever)
    print("Guardrails ...");        res["guardrails"] = guardrail_eval()
    idx = retriever.index
    chunks = idx.bm25.chunks if hasattr(idx, "bm25") else []
    res["chunks"] = chunk_stats(chunks) if chunks else {"note": "chunk stats need STORE_BACKEND=local"}
    if args.chunk_sweep:
        sizes = tuple(tuple(int(x) for x in p.split(":")) for p in args.sweep_sizes.split(",") if p) or DEFAULT_SWEEP
        print("Chunk-size sweep ...");  res["chunk_sweep"] = chunk_sweep(retriever.reranker, sizes)
    print("Threshold sweep ...");   res["threshold"] = sweep_eval(retriever)
    pipeline = RAGPipeline(retriever=retriever, logger=logger)
    if not args.retrieval_only:
        print("End-to-end ...");      res["end_to_end"] = end_to_end_eval(pipeline)
    print("Access control ...")
    if args.retrieval_only:
        import src.rag.pipeline as pm
        from src.rag.llm import GenerationResult
        from src.rag.schemas import Usage
        pm.generate = lambda q, s: GenerationResult("stub [1].", Usage())
    res["acl"] = acl_eval(pipeline)
    if not args.retrieval_only:
        res["latency_cost"] = latency_cost(logger)

    (OUT / "latest.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = to_markdown(res)
    (OUT / "latest.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
