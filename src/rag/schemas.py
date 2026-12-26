"""Shared data structures used across the pipeline."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Chunk:
    """A retrievable unit of text plus provenance for citation."""
    chunk_id: str
    text: str
    doc_id: str          # source filename (e.g., "AML-Policy.pdf")
    doc_title: str       # human title (e.g., "Anti-Money-Laundering Policy")
    section: str         # e.g., "§4.2" or "4.2 Customer Due Diligence"
    page: int            # 1-based page number in the source PDF
    # Roles allowed to retrieve this chunk. ("*",) = everyone. Set at ingest from config/acl.json.
    allowed_roles: tuple[str, ...] = ("*",)
    page_end: int = 0    # last page the chunk covers; 0 = same as `page` (old indexes)
    page_offset: int = 0  # pages before this publication in a merged PDF; page - page_offset is its own page
    heading: str = ""    # full section path, e.g. "Chapter VI – Customer Due Diligence › §42 Periodic Updation"

    def citation(self) -> str:
        """Human-readable source tag, e.g. 'AML Policy §4.2, page 3' or
        'FFIEC ... Suspicious Activity Reporting — Overview, pages 61–62'. Pages are the
        publication's own, also when it was read from a merged PDF."""
        sec = self.section_name
        sec = f"§{sec}" if sec[:1].isdigit() else sec
        first, last = self.page - self.page_offset, (self.page_end or self.page) - self.page_offset
        pages = f"page {first}" if last <= first else f"pages {first}–{last}"
        return f"{self.doc_title} {sec}, {pages}"

    @property
    def section_name(self) -> str:
        """The section, in full: `section` is cut at 80 characters, `heading` isn't."""
        last = self.heading.rpartition(" › ")[2]
        return last if len(self.section) == 80 and last.startswith(self.section) else self.section

    @property
    def titled_text(self) -> str:
        """The passage under the title of its publication and section. Search, the reranker
        and the model all read this: "The bank shall obtain ..." doesn't say on its own which
        regulator's rule it is, or what the rule is about."""
        return f"{self.doc_title} › {self.heading or self.section}\n{self.text}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    # Optional per-stage diagnostics (dense rank, bm25 rank, rerank score)
    debug: dict[str, Any] = field(default_factory=dict)


@dataclass
class Citation:
    marker: str          # e.g., "[1]"
    source: str          # e.g., "AML Policy §4.2, page 3"
    doc_id: str
    section: str
    page: int            # in the PDF file, like Chunk.page
    snippet: str
    page_end: int = 0
    title: str = ""      # the publication, without section and page
    chapter: str = ""    # what a numbered section belongs to
    page_offset: int = 0  # as in Chunk: page - page_offset is the publication's own page
    quote: str = ""      # the sentence of the passage that matters most to the claim
    quotes: list[str] = field(default_factory=list)   # all that carry it, in reading order


@dataclass
class CitationReport:
    """Result of checking the generated answer's [n] markers against the passages."""
    status: str = "uncited"                 # verified | partial | uncited
    valid_markers: list[int] = field(default_factory=list)
    invalid_markers: list[int] = field(default_factory=list)   # [n] beyond the passages given
    uncited_sentences: list[str] = field(default_factory=list)
    unsupported: list[dict[str, Any]] = field(default_factory=list)  # {sentence, marker, support}
    contradicted: list[dict[str, Any]] = field(default_factory=list)  # {sentence, markers, answer, source, source_text}


@dataclass
class Usage:
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None


@dataclass
class Answer:
    """What a question gets: a written answer (mode "answer"), or only the passages closest to
    it, in `citations`, with no language model involved (mode "passages")."""
    question: str
    answer: str
    refused: bool
    mode: str = "answer"
    citations: list[Citation] = field(default_factory=list)
    top_score: float = 0.0
    refusal_reason: str | None = None       # low_retrieval_score | model_insufficient | uncited
    request_id: str = ""
    citation_report: CitationReport | None = None
    outline: list[list[dict[str, Any]]] = field(default_factory=list)   # citations.outline()
    usage: Usage = field(default_factory=Usage)
    latency_ms: dict[str, float] = field(default_factory=dict)
    guardrails: list[str] = field(default_factory=list)   # checks that fired (blocked or not)
    searched_also: list[str] = field(default_factory=list)   # words added to the search (wording.py)
    withheld_answer: str | None = None      # audit only: never returned to the caller or cached

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Answer:
        return cls(
            question=d["question"], answer=d["answer"], refused=d["refused"], mode=d.get("mode", "answer"),
            citations=[Citation(**c) for c in d.get("citations", [])],
            top_score=d.get("top_score", 0.0), refusal_reason=d.get("refusal_reason"),
            request_id=d.get("request_id", ""),
            citation_report=CitationReport(**d["citation_report"]) if d.get("citation_report") else None,
            outline=d.get("outline", []),
            usage=Usage(**d.get("usage", {})), latency_ms=d.get("latency_ms", {}),
            guardrails=d.get("guardrails", []), searched_also=d.get("searched_also", []),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "question": self.question,
            "mode": self.mode,
            "answer": self.answer,
            "refused": self.refused,
            "refusal_reason": self.refusal_reason,
            "top_score": self.top_score,
            "citations": [asdict(c) for c in self.citations],
            "citation_report": asdict(self.citation_report) if self.citation_report else None,
            "outline": self.outline,
            "usage": asdict(self.usage),
            "latency_ms": self.latency_ms,
            "guardrails": self.guardrails,
            "searched_also": self.searched_also,
        }
