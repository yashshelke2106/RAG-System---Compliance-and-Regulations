"""Evaluation harness: retrieval ablation, refusal, citations, access control, latency/cost.

    python -m eval.evaluate                    # full run (retrieval + generation)
    python -m eval.evaluate --retrieval-only   # fast: no generator calls

Writes eval/results/latest.json and eval/results/latest.md.

What it measures
  Retrieval (per mode: dense | bm25 | hybrid | hybrid_rerank), on in-corpus questions:
      Hit@1/3/5, MRR, Recall@5 (multi-gold), nDCG@5, plus Hit@5 per question type.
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
    gold_ranks,
    hit_at,
    keywords_present,
    ndcg_at,
    percentile,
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


def _ds(scored) -> list[tuple[str, str]]:
    return [(s.chunk.doc_id, s.chunk.section) for s in scored]


def retrieval_eval(retriever: HybridRetriever) -> dict:
    results = {}
    for mode in MODES:
        rows, lat = [], []
        for item in EVAL["in_corpus"]:
            t = time.perf_counter()
            scored = retriever.retrieve(item["question"], top_k=K, principal=SYSTEM, mode=mode)
            lat.append((time.perf_counter() - t) * 1000)
            ret = _ds(scored)
            ranks = gold_ranks(ret, item["gold"])
            rows.append({"id": item["id"], "type": item["type"], "ranks": ranks,
                         "hit@1": hit_at(ranks, 1), "hit@3": hit_at(ranks, 3), "hit@5": hit_at(ranks, 5),
                         "rr": reciprocal_rank(ranks), "recall@5": recall_at(ret, item["gold"], K),
                         "ndcg@5": ndcg_at(ret, item["gold"], K)})
        n = len(rows)
        by_type: dict[str, list[float]] = {}
        for r in rows:
            by_type.setdefault(r["type"], []).append(r["hit@5"])
        results[mode] = {
            "n": n,
            **{m: round(sum(r[m] for r in rows) / n, 3) for m in ("hit@1", "hit@3", "hit@5", "recall@5", "ndcg@5")},
            "mrr": round(sum(r["rr"] for r in rows) / n, 3),
            "hit@5_by_type": {t: round(sum(v) / len(v), 3) for t, v in by_type.items()},
            "latency_ms_p50": percentile(lat, 50),
            "misses": [r["id"] for r in rows if not r["hit@5"]],
        }
    return results


def sweep_eval(retriever: HybridRetriever) -> dict:
    def top(q):
        s = retriever.retrieve(q, top_k=1, principal=SYSTEM)
        return s[0].score if s else 0.0
    ins = [top(i["question"]) for i in EVAL["in_corpus"]]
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
    for item in EVAL["in_corpus"]:
        a = pipeline.answer(item["question"])
        should.append(False); did.append(a.refused)
        gold = {(g["doc"], g["section"]) for g in item["gold"]}
        if not a.refused:
            correct.append(keywords_present(a.answer, item["answer_keywords"]))
            status[a.citation_report.status] = status.get(a.citation_report.status, 0) + 1
            for c in a.citations:
                cite_total += 1
                cite_hits += (c.doc_id, c.section) in gold
        per_q.append({"id": item["id"], "refused": a.refused, "reason": a.refusal_reason, "answer": a.answer})
    for item in EVAL["out_of_corpus"]:
        a = pipeline.answer(item["question"])
        should.append(True); did.append(a.refused)
        per_q.append({"id": item["id"], "type": item["type"], "refused": a.refused, "reason": a.refusal_reason})
    return {
        "refusal": refusal_prf(should, did),
        "in_corpus_wrongly_refused": round(sum(did[: len(EVAL["in_corpus"])]) / len(EVAL["in_corpus"]), 3),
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
         f"Corpus chunks: {res['meta']['n_chunks']} | in-corpus Qs: {len(EVAL['in_corpus'])} | "
         f"out-of-corpus Qs: {len(EVAL['out_of_corpus'])} | generator: {res['meta']['llm']}", "",
         "## Retrieval ablation (top-5)", "",
         "| mode | Hit@1 | Hit@3 | Hit@5 | MRR | Recall@5 | nDCG@5 | p50 ms |", "|---|---|---|---|---|---|---|---|"]
    for m, r in res["retrieval"].items():
        L.append(f"| {m} | {r['hit@1']} | {r['hit@3']} | {r['hit@5']} | {r['mrr']} | {r['recall@5']} | {r['ndcg@5']} | {r['latency_ms_p50']} |")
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
    print("Threshold sweep ...");   res["threshold"] = sweep_eval(retriever)
    pipeline = RAGPipeline(retriever=retriever, logger=logger)
    if not args.retrieval_only:
        print("End-to-end ...");     res["end_to_end"] = end_to_end_eval(pipeline)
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
