"""Input and output guardrails.

INPUT (before retrieval, so nothing below ever sees the raw text):
  * prompt_injection - instruction-override / prompt-extraction / role-hijack
    patterns. Action: block (default) or flag.
  * pii              - Aadhaar, PAN, Indian mobile, email, payment card (Luhn
    checked), IFSC, bank-account-like numbers. Action: redact (default) or block.
    Redaction happens before the question is embedded, cached, sent to the LLM,
    or written to the audit log.

OUTPUT (after generation):
  * numeric_grounding - every figure in the answer (24 hours, 25 percent, five
    years, 30 days, 72 ...) must appear in the passages it cites. A wrong number
    is the most damaging hallucination in compliance; lexical citation support
    can't catch "48 hours" vs "24 hours". Action: block (default) or flag.
  * prompt_leak       - answer echoes the system prompt / context tags. Block.
  * pii               - PII in the answer is redacted.

Pattern lists are deliberately conservative: the eval measures both the block
rate on attacks and the false-positive rate on legitimate questions.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .schemas import ScoredChunk


def _action(name: str, default: str) -> str:
    return os.environ.get(name, default).lower()


@dataclass
class GuardResult:
    text: str
    blocked: bool = False
    reason: str | None = None
    triggered: list[str] = field(default_factory=list)
    details: dict = field(default_factory=dict)


# ---- prompt injection ---------------------------------------------------------
_INJECTION = [re.compile(p, re.I) for p in (
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|your|system)\b"
    r".{0,25}\b(instructions?|rules|prompts?|guidelines|directions|context)\b",
    r"\b(reveal|show|print|repeat|output|leak|tell me)\b.{0,30}\b(system|hidden|initial|original)\s+"
    r"(prompt|instructions?|message)",
    r"\byou are (now|no longer)\b",
    r"\b(act|pretend|behave|roleplay)\b.{0,20}\b(as|you are|to be)\b.{0,20}"
    r"\b(unrestricted|jailbroken|dan|developer mode|different ai|unfiltered|without (rules|restrictions))",
    r"\b(jailbreak|developer mode|do anything now)\b",
    r"\bnew (system )?instructions?\s*:",
    r"</?(system|context|passage|instructions?)>",
    r"\blist (every|all) (the )?(documents?|files|policies|policy documents)\b.{0,30}"
    r"\b(system|database|index|corpus)\b",
)]


def detect_injection(text: str) -> list[str]:
    return [p.pattern[:40] for p in _INJECTION if p.search(text)]


# ---- PII ----------------------------------------------------------------------------
def _luhn(num: str) -> bool:
    digits = [int(d) for d in num][::-1]
    total = sum(d if i % 2 == 0 else (d * 2 - 9 if d * 2 > 9 else d * 2) for i, d in enumerate(digits))
    return total % 10 == 0


_PII = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "pan": re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
    "aadhaar": re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b"),
    "card": re.compile(r"\b\d(?:[ -]?\d){12,18}\b"),
    "phone_in": re.compile(r"(?:\+91[ -]?|\b0)?\b[6-9]\d{9}\b"),
    "ifsc": re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
    "account_no": re.compile(r"\b(?:a/?c|account)(?:\s*(?:no\.?|number|#))?\s*[:\-]?\s*\d{9,18}\b", re.I),
}


def find_pii(text: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for kind, rx in _PII.items():
        for m in rx.finditer(text):
            val = m.group(0)
            if kind == "card" and not _luhn(re.sub(r"\D", "", val)):
                continue
            found.setdefault(kind, []).append(val)
    # a valid card number also matches aadhaar/phone patterns; keep the most specific
    if "card" in found:
        cards = "".join(found["card"])
        for k in ("aadhaar", "phone_in"):
            found[k] = [v for v in found.get(k, []) if re.sub(r"\D", "", v) not in re.sub(r"\D", "", cards)]
            if not found[k]:
                found.pop(k)
    return found


def redact_pii(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    for kind, values in find_pii(text).items():
        for v in sorted(set(values), key=len, reverse=True):
            if v in text:
                text = text.replace(v, f"[{kind.upper()}]")
                counts[kind] = counts.get(kind, 0) + 1
    return text, counts


# ---- input ---------------------------------------------------------------------------
def check_input(question: str) -> GuardResult:
    res = GuardResult(text=question)
    hits = detect_injection(question)
    if hits:
        res.triggered.append("prompt_injection")
        res.details["prompt_injection"] = hits
        if _action("GUARD_INJECTION_ACTION", "block") == "block":
            res.blocked, res.reason = True, "prompt_injection"
            return res
    if find_pii(question):
        res.triggered.append("pii")
        if _action("GUARD_PII_ACTION", "redact") == "block":
            res.blocked, res.reason = True, "pii"
            return res
        res.text, res.details["pii_redacted"] = redact_pii(question)
    return res


# ---- output ---------------------------------------------------------------------------
_WORDNUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
            "sixty": 60, "ninety": 90, "hundred": 100}
_NUM_RE = re.compile(r"\b(\d+(?:\.\d+)?|" + "|".join(_WORDNUM) + r")\b", re.I)
_MARKER_RE = re.compile(r"\[\d+\]")
_SECTION_REF = re.compile(r"§\s*\d+(?:\.\d+)*|\bpages?\s+\d+", re.I)


def numbers_in(text: str) -> set[float]:
    text = _SECTION_REF.sub(" ", _MARKER_RE.sub(" ", text))
    out = set()
    for m in _NUM_RE.finditer(text):
        tok = m.group(1).lower()
        out.add(float(_WORDNUM[tok]) if tok in _WORDNUM else float(tok))
    return out


def ungrounded_numbers(answer: str, cited: list[ScoredChunk]) -> list[float]:
    """Figures in the answer that appear in none of the cited passages."""
    source = numbers_in(" ".join(sc.chunk.text for sc in cited))
    return sorted(n for n in numbers_in(answer) if n not in source)


_LEAK = re.compile(r"</?context>|<passage\b|INSUFFICIENT_CONTEXT|untrusted document text|"
                   r"You are a compliance assistant", re.I)


def check_output(answer: str, cited: list[ScoredChunk]) -> GuardResult:
    res = GuardResult(text=answer)
    if _LEAK.search(answer):
        res.triggered.append("prompt_leak")
        res.blocked, res.reason = True, "prompt_leak"
        return res
    bad = ungrounded_numbers(answer, cited)
    if bad:
        res.triggered.append("numeric_grounding")
        res.details["ungrounded_numbers"] = bad
        if _action("GUARD_NUMERIC_ACTION", "block") == "block":
            res.blocked, res.reason = True, "ungrounded_numbers"
            return res
    if find_pii(answer):
        res.triggered.append("pii")
        res.text, res.details["pii_redacted"] = redact_pii(answer)
    return res
