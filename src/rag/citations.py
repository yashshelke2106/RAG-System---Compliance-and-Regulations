"""Citation markers, extraction and verification.

Producing [n] markers is easy; the point is checking them. `verify_citations`
splits the answer into sentences and, for each one, checks that:

  1. it carries at least one marker (else it's an *uncited* sentence),
  2. every marker points to a passage that was actually given (else *invalid*),
  3. the cited passage lexically supports the sentence: at least
     CITATION_SUPPORT_THRESHOLD of the sentence's content words appear in it
     (else *unsupported*),
  4. the sentence doesn't reverse the duty in that passage, "must" against "must
     not" (else *contradicted*; see polarity.py).

Status: verified = every sentence cited and supported; partial = some cited;
uncited = no valid markers at all. Lexical overlap is a cheap, deterministic
first check; an NLI / LLM-judge entailment check is the stronger upgrade.

Unlike the original version, an answer that cites nothing no longer gets
every retrieved source attached as if it were grounded.
"""
from __future__ import annotations

import re

from .config import settings
from .polarity import duty_conflict
from .schemas import Citation, CitationReport, ScoredChunk

_MARKER_RE = re.compile(r"\[(\d+)\]")
_SENT_RE = re.compile(r"(?<=[.!?])\s+|(?<=\])\s+(?=[A-Z])")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an the of to in on for and or is are be by with as at that this it its from "
    "must shall may any all each who which where when within than not no under".split()
)


def build_citations(scored: list[ScoredChunk]) -> list[Citation]:
    cites: list[Citation] = []
    for i, sc in enumerate(scored, start=1):
        c = sc.chunk
        snippet = c.text.strip().replace("\n", " ")
        if len(snippet) > 240:
            snippet = snippet[:237] + "..."
        cites.append(
            Citation(
                marker=f"[{i}]",
                source=c.citation(),
                doc_id=c.doc_id,
                section=c.section,
                page=c.page,
                snippet=snippet,
            )
        )
    return cites


def used_markers(answer: str) -> set[int]:
    return {int(m) for m in _MARKER_RE.findall(answer)}


def filter_to_used(answer: str, citations: list[Citation]) -> list[Citation]:
    """Keep only citations the answer actually references (no fallback to 'all')."""
    used = used_markers(answer)
    return [c for c in citations if int(c.marker.strip("[]")) in used]


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(_MARKER_RE.sub(" ", text.lower())) if w not in _STOP}


def support_score(sentence: str, passage: str) -> float:
    words = _content_words(sentence)
    if not words:
        return 1.0
    return len(words & _content_words(passage)) / len(words)


def split_sentences(answer: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(answer.strip()) if s.strip()]


def verify_citations(answer: str, scored: list[ScoredChunk], threshold: float | None = None) -> CitationReport:
    threshold = settings.citation_support_threshold if threshold is None else threshold
    n = len(scored)
    report = CitationReport()
    valid: set[int] = set()
    invalid: set[int] = set()
    cited_sentences = 0
    sentences = split_sentences(answer)

    for sent in sentences:
        markers = [int(m) for m in _MARKER_RE.findall(sent)]
        good = [m for m in markers if 1 <= m <= n]
        invalid.update(m for m in markers if not 1 <= m <= n)
        if not good:
            report.uncited_sentences.append(sent)
            continue
        cited_sentences += 1
        valid.update(good)
        # A sentence is supported if ANY of its cited passages supports it.
        best = max(support_score(sent, scored[m - 1].chunk.text) for m in good)
        if best < threshold:
            report.unsupported.append({"sentence": sent, "markers": good, "support": round(best, 3)})
        conflict = duty_conflict(sent, [scored[m - 1].chunk.text for m in good])
        if conflict:
            report.contradicted.append({"sentence": sent, "markers": good, **conflict})

    report.valid_markers = sorted(valid)
    report.invalid_markers = sorted(invalid)
    if not valid:
        report.status = "uncited"
    elif cited_sentences == len(sentences) and not report.unsupported and not report.contradicted:
        report.status = "verified"
    else:
        report.status = "partial"
    return report


def strip_invalid_markers(answer: str, n_passages: int) -> str:
    return _MARKER_RE.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= n_passages else "", answer).strip()
