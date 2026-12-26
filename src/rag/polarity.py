"""Catch answers that reverse the rule they cite.

Word overlap can't tell "must not open anonymous accounts" from "must open anonymous
accounts". For each answer sentence this finds the closest clause in the cited passage
and compares what the two say about duty:

    prohibit    must not, may not, prohibited, no bank shall
    waive       need not, is not required to, there shall be no need
    oblige      must, shall, should, is required to
    permit      may, can, is allowed to

A rule-based check: cheap, deterministic and explainable, but it only sees explicit
wording. An entailment (NLI) model is the stronger version of the same idea.
"""
from __future__ import annotations

import re

_ADV = r"(?:\s+(?:also|only|ever|then|therefore|generally|be))?"
_ACTOR = r"(?:bank|person|institution|director|officer|employee|agent|country|entity|individual|party|customer|one)"
_PROHIBIT = re.compile(
    rf"\b(?:must|shall|may|can|should|could){_ADV}\s*(?:not|never)\b|\bcannot\b|\b(?:mustn|can|shouldn)['’]t\b"
    r"|\b(?:prohibit(?:s|ed|ing)?|forbidden|forbids?|barred|avoid(?:s|ing)?|refrains?)\b|\bnot\s+(?:be\s+)?(?:permitted|allowed|permissible)\b"
    r"|\b(?:(?:shall|must|should|may|will)\s+be\s+)?(?:required|obliged|obligated)\s+not\s+to\b"
    r"|\bno\s+(?:\w+\s+){1,3}(?:shall|may|must|can|should)\b|\bneither\b.{0,60}\b(?:shall|may|must)\b"
    # "No bank, and no director, officer or agent of a bank that reports ..., may notify": the verb comes late
    rf"|\bno\s+(?:\w+\s+){{0,2}}{_ACTOR}(?=,|\s+(?:or|and|of|to|in|that|which|who)\b)[^.;:]{{0,160}}?\b(?:shall|may|must|can|should)\b",
    re.I)
# "situations in which verification cannot be completed": something that can't be done, not something forbidden
_UNABLE = re.compile(r"(\b(?:if|when|whenever|where|wherever|whether|because|unless|in\s+which)\b[^,;]{0,80}?)"
                     r"\b(?:can\s*not|can['’]t)\b", re.I)
# "but it cannot exceed USD 1,000": how far a permission goes, not a ban. The figure has a check of its own.
_LIMIT = re.compile(r"\b(?:cannot|(?:can|must|shall|may|should)\s+not)\s+"
                    r"(?:exceed|be\s+(?:more|higher|greater|longer|later)\s+than)\b", re.I)
_WAIVE = re.compile(
    r"\bneed\s+not\b|\b(?:(?:must|shall|may|will|should)\s+)?(?:not|never)\s+(?:be\s+)?(?:required|obliged|obligated|necessary|mandatory)\b"
    r"|\b(?:do|does|did)(?:\s+not|n['’]t)\s+(?:need|have)\s+to\b|\bexempt(?:ed)?\s+from\b"
    r"|\b(?:there\s+(?:shall|will|may|should)\s+be\s+)?no\s+(?:need|requirement|obligation|necessity)\b", re.I)
_OBLIGE = re.compile(
    r"\b(?:must|shall|should|ought\s+to)\b|\b(?:is|are|be|being)\s+(?:\w+\s+)?(?:required|obliged|obligated)\b"
    r"|\b(?:requires?|required\s+to|mandatory|ha(?:s|ve)\s+to|(?<!\bthe\s)needs?\s+to)\b", re.I)
_PERMIT = re.compile(r"\b(?:may|can)\b|\b(?:permitted|allowed|permits?|allows?)\b", re.I)

# Where one duty ends and the next begins ("shall not do this, and instead do that"), and
# sentence ends, including ones glued to a footnote number ("affiliate.120 31 CFR ...").
_CLAUSE = re.compile(r"(?<=[.;:!?])\s+|(?<=[a-z]\.)\d{1,3}\s+(?=[A-Z0-9])|,?\s+(?:but|however|whereas|although)\s+"
                     r"|,?\s+and\s+(?=(?:must|shall|may|should)\b)|,?\s+and\s+(?=instead\b)",
                     re.I)
# "Prohibited, except for X" and "an exception permits X" state one rule from two sides.
_EXCEPTION = re.compile(r"\b(?:except(?:ion|ions|ed)?|unless|other\s+than|notwithstanding)\b", re.I)
_TOKEN = re.compile(r"[a-z0-9]+")
_IGNORE = set(
    "a an the of to in on for and or is are be been being by with as at that this it its from any all each who which "
    "where when within than such their they them then also only not no never cannot must shall may can should could "
    "avoid refrain need needs required requires require obliged permitted allowed allow allows prohibited prohibit "
    "prohibits forbidden mandatory have has do does will would if unless".split())

HARD = frozenset({("prohibit", "oblige"), ("prohibit", "permit"), ("oblige", "prohibit"), ("permit", "prohibit"),
                  ("waive", "oblige"), ("oblige", "waive")})
MIN_OVERLAP = 0.4
MIN_CLAIM_WORDS = 5


def duties(text: str) -> set[str]:
    """Duty classes in a clause. Each form is removed once found, so "must not" is only
    `prohibit` and "shall not be required to" is only `waive`."""
    out = set()
    text = _UNABLE.sub(r"\1", text)
    for name, rx in (("waive", _WAIVE), ("prohibit", _PROHIBIT), ("oblige", _OBLIGE), ("permit", _PERMIT)):
        if rx.search(text):
            out.add(name)
            text = rx.sub(" ", text)
    if "oblige" in out:                    # "may be required to": a duty, not a permission
        out.discard("permit")
    return out


def stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    return w.rstrip("e") if len(w) > 3 else w


def _words(text: str) -> set[str]:
    return {stem(w) for w in _TOKEN.findall(re.sub(r"\[\d+\]", " ", text.lower())) if w not in _IGNORE}


def _claims(sentence: str) -> list[str]:
    """The parts of a sentence that each state a duty of their own: "the bank may use a
    relative's number, but must record this". Short ones stay with the part before."""
    out: list[str] = []
    for part in _CLAUSE.split(sentence):
        if out and (len(_words(part)) < MIN_CLAIM_WORDS or len(_words(out[-1])) < MIN_CLAIM_WORDS):
            out[-1] += ", " + part
        else:
            out.append(part)
    return out


def duty_conflict(sentence: str, passages: list[str]) -> dict | None:
    """Details of a reversal, or None. Reported only when every closely matching clause
    disagrees, so a passage that states both a rule and its exception isn't flagged.
    Sentences that spell out an exception are left alone: they mix two duties."""
    if _EXCEPTION.search(sentence):
        return None
    return next(filter(None, (_conflict(part, passages) for part in _claims(sentence))), None)


def _conflict(claimed: str, passages: list[str]) -> dict | None:
    claim, words = duties(_LIMIT.sub(" ", claimed)), _words(claimed)
    if not claim or not words:
        return None
    scored = []
    for passage in passages:
        for clause in _CLAUSE.split(passage):
            found = duties(clause)
            if found:
                scored.append((len(words & _words(clause)) / len(words), found, clause.strip()))
    if not scored:
        return None
    best = max(s for s, _, _ in scored)
    if best < MIN_OVERLAP:
        return None
    near = [(f, c) for s, f, c in scored if s >= best - 0.1]
    if any(claim & f or _EXCEPTION.search(c) for f, c in near):
        return None
    for found, clause in near:
        for a in claim:
            for b in found:
                if (a, b) in HARD:
                    return {"answer": a, "source": b, "source_text": clause[:240]}
    return None
