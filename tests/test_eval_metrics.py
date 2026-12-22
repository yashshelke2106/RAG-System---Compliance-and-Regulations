from eval.metrics import (
    evidence_share,
    gold_ranks,
    hit_at,
    keywords_present,
    ndcg_at,
    recall_at,
    reciprocal_rank,
    refusal_prf,
    threshold_sweep,
)

GOLD = [{"doc": "A.pdf", "section": "§4.1"}, {"doc": "A.pdf", "section": "§4.2"}]


def test_rank_metrics():
    ret = [("B.pdf", "§1"), ("A.pdf", "§4.2"), ("A.pdf", "§4.1")]
    ranks = gold_ranks(ret, GOLD)
    assert ranks == [2, 3]
    assert hit_at(ranks, 1) == 0 and hit_at(ranks, 3) == 1
    assert reciprocal_rank(ranks) == 0.5
    assert recall_at(ret, GOLD, 2) == 0.5 and recall_at(ret, GOLD, 3) == 1.0
    assert 0 < ndcg_at(ret, GOLD, 3) < 1


def test_ndcg_perfect_and_duplicate_sections():
    assert ndcg_at([("A.pdf", "§4.1"), ("A.pdf", "§4.2")], GOLD, 5) == 1.0
    # two chunks from the same gold section shouldn't double count
    assert ndcg_at([("A.pdf", "§4.1"), ("A.pdf", "§4.1")], GOLD, 5) < 1.0


def test_refusal_prf_and_sweep():
    r = refusal_prf([True, True, False, False], [True, False, True, False])
    assert r["precision"] == 0.5 and r["recall"] == 0.5
    rows = threshold_sweep([0.9, 0.8], [0.1, 0.3], [0.2, 0.5])
    assert rows[1]["f1"] == 1.0 and rows[0]["recall"] == 0.5


def test_keywords():
    assert keywords_present("Report within 24 Hours.", ["24 hours"])
    assert not keywords_present("Report soon.", ["24 hours"])


def test_gate_detects_regression_and_leak():
    from eval.gate import check
    res = {"retrieval": {"hybrid_rerank": {"hit@5": 0.8}}, "acl": {"leakage_rate": 0.2}}
    fails = check(res, {"retrieval.hybrid_rerank.hit@5": 0.9, "acl.leakage_rate_max": 0.0, "_comment": ""})
    assert len(fails) == 2
    assert check({"retrieval": {"hybrid_rerank": {"hit@5": 0.95}}, "acl": {"leakage_rate": 0}},
                 {"retrieval.hybrid_rerank.hit@5": 0.9, "acl.leakage_rate_max": 0.0}) == []


def test_precision_at_k():
    from eval.metrics import precision_at
    ret = [("A.pdf", "§4.1"), ("B.pdf", "§1"), ("A.pdf", "§4.2"), ("C.pdf", "§2")]
    assert precision_at(ret, GOLD, 1) == 1.0
    assert precision_at(ret, GOLD, 4) == 0.5
    assert precision_at(ret, GOLD, 0) == 0.0


def test_page_gold_matching():
    from eval.metrics import matches, precision_at, recall_at
    gold = [{"doc": "B.pdf", "pages": [45, 46]}, {"doc": "B.pdf", "pages": [90]}]
    ret = [("B.pdf", "§3", 44, 45), ("B.pdf", "§3", 47, 48), ("A.pdf", "§1", 45, 45), ("B.pdf", "§7", 90, 90)]
    assert matches(ret[0], gold[0]) and not matches(ret[1], gold[0]) and not matches(ret[2], gold[0])
    assert recall_at(ret, gold, 1) == 0.5 and recall_at(ret, gold, 4) == 1.0
    assert precision_at(ret, gold, 4) == 0.5


def test_bootstrap_ci():
    from eval.metrics import bootstrap_ci
    lo, hi = bootstrap_ci([1.0] * 19 + [0.0] * 18)
    assert lo < 19 / 37 < hi and hi - lo > 0.25          # 37 questions: a wide interval
    assert bootstrap_ci([1.0] * 10) == [1.0, 1.0]


def test_evidence_share_ignores_spacing_but_needs_the_phrase():
    passages = ["Retain  records for at\nleast five years.", "Report within 30 days."]
    assert evidence_share(["at least five years", "30 days"], passages) == 1.0
    assert evidence_share(["at least five years", "10 days"], passages) == 0.5
