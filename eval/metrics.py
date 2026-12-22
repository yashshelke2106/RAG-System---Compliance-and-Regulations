"""Pure metric functions (no models), so they are unit-tested."""
from __future__ import annotations

import math
import random
import re

Retrieved = tuple  # (doc, section, page, page_end)


def matches(ret: tuple, item: dict) -> bool:
    """A retrieved chunk satisfies a gold item if the document matches and either the
    section matches ({doc, section}) or its page span overlaps the gold pages
    ({doc, pages: [...]}). Page labels survive any change of chunk size."""
    doc, section = ret[0], ret[1]
    if doc != item["doc"]:
        return False
    if "pages" in item:
        first = ret[2] if len(ret) > 2 else 0
        last = (ret[3] if len(ret) > 3 else 0) or first
        return any(first <= p <= last for p in item["pages"])
    return section == item.get("section")


def _hits(retrieved, gold):
    return [any(matches(r, g) for g in gold) for r in retrieved]


def gold_ranks(retrieved: list, gold: list[dict]) -> list[int]:
    """1-based ranks of retrieved chunks that satisfy any gold item."""
    return [i for i, ok in enumerate(_hits(retrieved, gold), start=1) if ok]


def hit_at(ranks: list[int], k: int) -> float:
    return 1.0 if ranks and ranks[0] <= k else 0.0


def reciprocal_rank(ranks: list[int]) -> float:
    return 1.0 / ranks[0] if ranks else 0.0


def recall_at(retrieved: list, gold: list[dict], k: int) -> float:
    """Fraction of gold items (required facts) satisfied within the top-k."""
    if not gold:
        return 0.0
    top = retrieved[:k]
    return sum(1 for g in gold if any(matches(r, g) for r in top)) / len(gold)


def squash(s: str) -> str:
    """Lower case without whitespace: PDFs that lose or add spaces still match."""
    return re.sub(r"\s+", "", s.lower().replace("‐", "-").replace("–", "-"))


def evidence_share(phrases: list[str], passages: list[str]) -> float:
    """Share of the phrases an answer depends on that the passages contain. Page recall says
    the right page was found; this says the part of it that holds the answer was."""
    text = "\n".join(squash(p) for p in passages)
    return sum(squash(p) in text for p in phrases) / len(phrases)


def ndcg_at(retrieved: list, gold: list[dict], k: int) -> float:
    """Each gold item earns gain once, at the first rank that satisfies it."""
    done, dcg = set(), 0.0
    for i, r in enumerate(retrieved[:k], start=1):
        new = [j for j, g in enumerate(gold) if j not in done and matches(r, g)]
        if new:
            dcg += 1.0 / math.log2(i + 1)
            done.update(new)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / idcg if idcg else 0.0


def refusal_prf(should_refuse: list[bool], did_refuse: list[bool]) -> dict:
    """'Refuse' is the positive class. Precision = of refusals, how many were right;
    recall = of questions that should be refused, how many were."""
    tp = sum(s and d for s, d in zip(should_refuse, did_refuse))
    fp = sum((not s) and d for s, d in zip(should_refuse, did_refuse))
    fn = sum(s and (not d) for s, d in zip(should_refuse, did_refuse))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3), "tp": tp, "fp": fp, "fn": fn}


def threshold_sweep(in_scores: list[float], ooc_scores: list[float], thresholds: list[float]) -> list[dict]:
    """Gate-1 only: refuse iff top rerank score < t. Lets you pick REFUSAL_THRESHOLD
    from data instead of guessing."""
    rows = []
    for t in thresholds:
        should = [False] * len(in_scores) + [True] * len(ooc_scores)
        did = [s < t for s in in_scores] + [s < t for s in ooc_scores]
        rows.append({"threshold": t, **refusal_prf(should, did)})
    return rows


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return round(v[min(len(v) - 1, max(0, round(p / 100 * (len(v) - 1))))], 2)


def keywords_present(answer: str, keywords: list[str]) -> bool:
    a = answer.lower()
    return all(k.lower() in a for k in keywords)


def precision_at(retrieved: list, gold: list[dict], k: int) -> float:
    """Share of the top-k chunks that belong to a gold section. Upper bound is
    (relevant chunks available)/k, so with one short gold section P@5 can't exceed
    ~0.2-0.4 even for a perfect retriever; read it next to recall, not alone."""
    if k <= 0:
        return 0.0
    return sum(_hits(retrieved[:k], gold)) / k


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 0) -> list[float]:
    """95% interval for the mean, resampling questions. With a few dozen questions this
    is wide, which is the point: it shows which differences between modes are noise."""
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n_boot))
    return [round(means[int(0.025 * n_boot)], 3), round(means[int(0.975 * n_boot) - 1], 3)]


def describe(values: list[float]) -> dict:
    if not values:
        return {}
    v = sorted(values)
    return {"n": len(v), "min": v[0], "p50": percentile(v, 50), "p90": percentile(v, 90),
            "max": v[-1], "mean": round(sum(v) / len(v), 1)}
