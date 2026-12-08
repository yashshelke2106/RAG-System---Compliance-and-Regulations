"""Pure metric functions (no models), so they are unit-tested."""
from __future__ import annotations

import math


def gold_ranks(retrieved: list[tuple[str, str]], gold: list[dict]) -> list[int]:
    """1-based ranks at which each retrieved (doc, section) matches any gold pair."""
    g = {(x["doc"], x["section"]) for x in gold}
    return [i for i, ds in enumerate(retrieved, start=1) if ds in g]


def hit_at(ranks: list[int], k: int) -> float:
    return 1.0 if ranks and ranks[0] <= k else 0.0


def reciprocal_rank(ranks: list[int]) -> float:
    return 1.0 / ranks[0] if ranks else 0.0


def recall_at(retrieved: list[tuple[str, str]], gold: list[dict], k: int) -> float:
    """Fraction of distinct gold sections found in the top-k (matters for cross-doc questions)."""
    g = {(x["doc"], x["section"]) for x in gold}
    return len(g & set(retrieved[:k])) / len(g) if g else 0.0


def ndcg_at(retrieved: list[tuple[str, str]], gold: list[dict], k: int) -> float:
    g = {(x["doc"], x["section"]) for x in gold}
    seen, dcg = set(), 0.0
    for i, ds in enumerate(retrieved[:k], start=1):
        if ds in g and ds not in seen:   # count each gold section once
            dcg += 1.0 / math.log2(i + 1)
            seen.add(ds)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(g), k) + 1))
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


def precision_at(retrieved: list[tuple[str, str]], gold: list[dict], k: int) -> float:
    """Share of the top-k chunks that belong to a gold section. Upper bound is
    (relevant chunks available)/k, so with one short gold section P@5 can't exceed
    ~0.2-0.4 even for a perfect retriever; read it next to recall, not alone."""
    if k <= 0:
        return 0.0
    g = {(x["doc"], x["section"]) for x in gold}
    return sum(1 for ds in retrieved[:k] if ds in g) / k


def describe(values: list[float]) -> dict:
    if not values:
        return {}
    v = sorted(values)
    return {"n": len(v), "min": v[0], "p50": percentile(v, 50), "p90": percentile(v, 90),
            "max": v[-1], "mean": round(sum(v) / len(v), 1)}
