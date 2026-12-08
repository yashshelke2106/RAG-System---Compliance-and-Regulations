"""CI quality gate: compare eval/results/latest.json against eval/thresholds.json.

    python -m eval.evaluate --retrieval-only && python -m eval.gate
Exits 1 (failing the build) on any regression below threshold or any ACL leak.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent


def lookup(d: dict, dotted: str):
    for part in dotted.split("."):
        d = d[part]
    return d


def check(results: dict, thresholds: dict) -> list[str]:
    failures = []
    for key, bound in thresholds.items():
        if key.startswith("_"):
            continue
        if key.endswith("_max"):
            actual = lookup(results, key[: -len("_max")])
            if actual > bound:
                failures.append(f"{key[:-4]} = {actual} > max {bound}")
        else:
            actual = lookup(results, key)
            if actual < bound:
                failures.append(f"{key} = {actual} < min {bound}")
    return failures


def main() -> int:
    results = json.loads((HERE / "results" / "latest.json").read_text())
    thresholds = json.loads((HERE / "thresholds.json").read_text())
    failures = check(results, thresholds)
    for f in failures:
        print("FAIL", f)
    print("Eval gate:", "FAILED" if failures else "passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
