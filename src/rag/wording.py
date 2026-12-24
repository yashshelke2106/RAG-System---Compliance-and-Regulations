"""Search in the words of the documents.

People ask whether they may "alert the customer"; the rule says "tip-off". The small search
models don't connect the two, and a spelling mistake loses them altogether. This module finds
what to add to the search: the legal term for an everyday phrase (config/glossary.json), and
the word the documents use for one they don't contain. Words are only ever added, so a wrong
guess is noise and doesn't replace the question; and the model reads the question as asked.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .access import Principal, can_access
from .config import settings
from .schemas import Chunk

_WORD_RE = re.compile(r"[a-z]+", re.I)
_ENDING = r"(?:'s|e?s|e?d|ing)?"
_ENDING_RE = re.compile("(?:e?s|e?d|ing)$")


@lru_cache(maxsize=2)
def _glossary(path: str) -> list[tuple[str, re.Pattern]]:
    p = Path(path)
    terms = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    between = r"\W+(?:\w+\W+){0,2}?"

    def pattern(phrase: str) -> str:
        if phrase.isupper():                                        # an abbreviation: "STR" isn't in "string"
            return rf"\b{phrase}s?\b"
        return r"(?i:\b" + between.join(re.escape(w) + _ENDING for w in phrase.split()) + r"\b)"
    return [(term, re.compile("|".join(map(pattern, phrases))))
            for term, phrases in terms.items() if not term.startswith("_")]


def glossary_version() -> str:
    p = settings.glossary_file
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.exists() else ""


def legal_terms(question: str) -> list[str]:
    """The rules' own words for the everyday phrases in a question."""
    asked = question.lower()
    return [term for term, phrase in _glossary(str(settings.glossary_file))
            if phrase.search(question) and term.lower() not in asked]


def words_of(texts: Iterable[str]) -> Counter:
    return Counter(w for t in texts for w in _WORD_RE.findall(t.lower()))


@dataclass
class DocumentWords:
    """The words of each document, kept apart: a suggestion may only come from documents the
    reader can open, or it would give away what the others are about."""
    documents: list[tuple[Chunk, Counter]]          # any passage of the document (for its roles), its words

    @classmethod
    def of(cls, chunks: Iterable[Chunk]) -> DocumentWords:
        by_doc: dict[str, list[Chunk]] = {}
        for c in chunks:
            by_doc.setdefault(c.doc_id, []).append(c)
        return cls([(cs[0], words_of(c.text for c in cs)) for cs in by_doc.values()])

    def for_reader(self, principal: Principal | None) -> Counter:
        return sum((words for passage, words in self.documents if can_access(principal, passage)), Counter())


def search_terms(question: str, words: Mapping[str, int]) -> list[str]:
    return legal_terms(question) + spellings(question, words)


def with_terms(question: str, terms: list[str]) -> str:
    return f"{question} ({', '.join(terms)})" if terms else question


def _distance(a: str, b: str, most: int) -> int:
    """Letters to insert, drop, replace or swap to get from a to b; most + 1 if it takes more."""
    if abs(len(a) - len(b)) > most:
        return most + 1
    last, row = [], list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        before, last, row = last, row, [i]
        for j, y in enumerate(b, 1):
            cost = min(last[j] + 1, row[j - 1] + 1, last[j - 1] + (x != y))
            if i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                cost = min(cost, before[j - 2] + 1)
            row.append(cost)
        if min(row) > most:
            return most + 1
    return row[-1]


def spellings(question: str, words: Mapping[str, int]) -> list[str]:
    """For each word the documents don't contain, the closest one they do: one letter off, or
    two in a long word. The first letter must agree, and the word must occur a few times."""
    found = []
    for word in dict.fromkeys(_WORD_RE.findall(question.lower())):
        if len(word) < 5 or word in words or _ENDING_RE.sub("", word) in words:
            continue
        most = 1 if len(word) < 8 else 2
        near = [(d, -n, w) for w, n in words.items() if n >= 3 and w[0] == word[0] and len(w) >= 5
                and (d := _distance(word, w, most)) <= most]
        if near:
            found.append(min(near)[2])
    return found
