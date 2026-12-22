"""Citation markers, extraction and verification.

Producing [n] markers is easy; the point is checking them. `verify_citations`
splits the answer into sentences and, for each one, checks that:

  1. it carries at least one marker (else it's an *uncited* sentence),
  2. every marker points to a passage that was actually given (else *invalid*),
  3. the cited passages lexically support the sentence: at least
     CITATION_SUPPORT_THRESHOLD of its content words appear in them, taken together
     when it cites several (else *unsupported*),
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
from .polarity import duty_conflict, stem
from .schemas import Citation, CitationReport, ScoredChunk

_MARKER_RE = re.compile(r"\[(\d+)\]")
# Sentence ends: a full stop, "!" or "?" and any closing quote or bracket, or a citation
# marker followed by a new sentence. Checked against _ABBREV before splitting.
_SENT_RE = re.compile(r"(?<=[.!?])[\"')\u201d\u2019]*\s+|(?<=\])\s+(?=[A-Z])")
# "U.S. banks", "Rs. 50,000", "e.g. passports", "No. 81": the full stop doesn't end a sentence.
_ABBREV = re.compile(r"\b(?:(?:[A-Z]\.){2,}|(?:e\.g|i\.e|vs|cf|Rs|Art|Sec|Para|Fig|Eq|Ch|Mr|Mrs|Ms|Dr|approx)\.)$")
_NUMBERED = re.compile(r"\bNos?\.$")            # an abbreviation only before a digit; "No. A bank ..." is an answer
_YES_NO = re.compile(r"^(?:yes|no)[.,!]?$", re.I)
_LEADING_MARKERS = re.compile(r"^((?:\[\d+\]\s*)+)")
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an the of to in on for and or is are be by with as at that this it its from "
    "must shall may any all each who which where when within than not no under".split()
)


def excerpt(text: str, claim: str, width: int = 320) -> str:
    """The part of a passage that a claim rests on, so a reader can check the answer against
    the source's own words. The start of the passage is often about something else."""
    text = " ".join(text.split())
    if len(text) <= width:
        return text
    words = _content_words(claim)
    sentences = {0} | {m.end() for m in re.finditer(r"(?<=[.;:])\s", text)}
    starts = sentences | {text.rfind(" ", 0, i) + 1 for i in range(0, len(text) - width, 40)}

    def score(s: int) -> int:                # an amount or a deadline is what a reader looks for first
        return sum(3 if w[0].isdigit() else 1 for w in words & _content_words(text[s:s + width]))
    # Among equals, the last sentence start: the quote then opens with the sentence that makes the point.
    start = max(starts, key=lambda s: (score(s), s in sentences, s)) if words else 0
    piece = text[start:start + width]
    if start + width < len(text):
        piece = piece.rsplit(" ", 1)[0] + " …"
    return ("… " if start else "") + piece


def build_citations(scored: list[ScoredChunk], answer: str = "") -> list[Citation]:
    claims: dict[int, str] = {}
    before = ""                  # "No, it isn't mandatory. But ... [1]": the marker stands for both sentences
    for sentence in split_sentences(answer):
        before = f"{before} {sentence}"
        if markers := used_markers(sentence):
            for m in markers:
                claims[m] = f"{claims.get(m, '')} {before}"
            before = ""
    cites: list[Citation] = []
    for i, sc in enumerate(scored, start=1):
        c = sc.chunk
        cites.append(
            Citation(
                marker=f"[{i}]",
                source=c.citation(),
                doc_id=c.doc_id,
                section=c.section,
                page=c.page,
                page_end=c.page_end or c.page,
                snippet=excerpt(c.text, claims.get(i, "")),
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
    return {stem(w) for w in _WORD_RE.findall(_MARKER_RE.sub(" ", text.lower())) if w not in _STOP}


def support_score(sentence: str, passage: str) -> float:
    words = _content_words(sentence)
    if not words:
        return 1.0
    return len(words & _content_words(passage)) / len(words)


def split_sentences(answer: str) -> list[str]:
    """Sentences, each with its own citation markers.

    Models write both "... five years [1]." and "... five years. [1]". In the second form
    the marker follows the full stop but still belongs to the sentence before it. Splitting
    them apart would make the sentence look uncited, and none of the checks below would run
    on it."""
    text, pieces, start = answer.strip(), [], 0
    for m in _SENT_RE.finditer(text):
        before, after = text[start:m.start()], text[m.end():m.end() + 1]
        if after.islower() or _ABBREV.search(before) or (after.isdigit() and _NUMBERED.search(before)):
            continue
        pieces.append(text[start:m.end()].strip())
        start = m.end()
    pieces.append(text[start:].strip())

    out: list[str] = []
    for piece in pieces:
        lead = _LEADING_MARKERS.match(piece)
        if lead and out:
            out[-1] += " " + lead.group(1).strip()
            piece = piece[lead.end():].strip()
        if piece and out and _YES_NO.match(out[-1]):
            out[-1] += " " + piece          # "Yes." makes no claim of its own
        elif piece:
            out.append(piece)
    return out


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
        # "US rules ...; FATF ...; RBI ... [1][3][4]": each passage backs its own part.
        best = support_score(sent, "\n".join(scored[m - 1].chunk.titled_text for m in good))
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
