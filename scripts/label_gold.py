"""Propose gold pages for eval questions from their anchor phrases.

For each question in eval/eval_set.json with `anchors`, find pages of its `doc` (within
`page_range` if given) whose text contains ALL anchors. Matching ignores case and ALL
whitespace, so PDFs that lose spaces in extraction still match. Pages are ranked by
anchor frequency; the top candidates are printed with a snippet for human review.

    python -m scripts.label_gold            # print candidates
    python -m scripts.label_gold --write    # also fill empty `gold` with the top pages
    python -m scripts.label_gold --check    # is every evidence phrase still on its gold pages?
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.metrics import squash  # noqa: E402
from src.rag.chunking import clean_text  # noqa: E402
from src.rag.ingest import read_pdf_pages  # noqa: E402

EVAL = ROOT / "eval" / "eval_set.json"


def snippet(text: str, anchor: str, width: int = 220) -> str:
    rx = re.compile(r"\s*".join(map(re.escape, anchor.replace(" ", ""))), re.I)
    m = rx.search(text)
    if not m:
        return text[:width].replace("\n", " ")
    a = max(0, m.start() - 80)
    return text[a:a + width].replace("\n", " ")


def check(data: dict, raw: Path) -> list[str]:
    """Evidence phrases that aren't on their question's gold pages. The labels are page
    numbers, so a document that gains one page in a new edition breaks all that follow."""
    text: dict[str, list[str]] = {}
    problems = []
    for item in data["in_corpus"] + data["held_out"]["in_corpus"]:
        for doc in {g["doc"] for g in item["gold"]} - set(text):
            text[doc] = [squash(clean_text(p.text)) for p in read_pdf_pages(raw / doc)]
        if any(min(g["pages"], default=0) > len(text[g["doc"]]) for g in item["gold"]):
            continue                 # the corpus was built without this part; the eval skips the question too
        found = "\n".join(text[g["doc"]][p - 1] for g in item["gold"] for p in g["pages"] if p <= len(text[g["doc"]]))
        problems += [f"{item['id']}: {e!r}" for e in item.get("evidence", []) if squash(e) not in found]
    return problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--top", type=int, default=4)
    args = ap.parse_args()
    data = json.loads(EVAL.read_text(encoding="utf-8"))
    if args.check:
        problems = check(data, ROOT / "data" / "raw")
        print("\n".join(["Evidence not on its gold pages:", *problems]) if problems else "Labels match the corpus.")
        sys.exit(1 if problems else 0)
    cache: dict[str, list] = {}
    for item in data["in_corpus"]:
        if not item.get("anchors"):
            continue
        doc = item["doc"]
        if doc not in cache:
            pages = read_pdf_pages(ROOT / "data" / "raw" / doc)
            cache[doc] = [(p.page, clean_text(p.text), squash(clean_text(p.text))) for p in pages]
        lo, hi = item.get("page_range", [1, 10**6])
        anchors = [squash(a) for a in item["anchors"]]
        scored = []
        for page, text, sq in cache[doc]:
            if lo <= page <= hi and all(a in sq for a in anchors):
                scored.append((sum(sq.count(a) for a in anchors), page, text))
        scored.sort(key=lambda x: (-x[0], x[1]))
        print(f"\n[{item['id']}] {item['question']}\n   anchors={item['anchors']}  matching pages={len(scored)}")
        for score, page, text in scored[: args.top]:
            print(f"   p{page:4d} score={score:3d} | {snippet(text, item['anchors'][0])}")
        if args.write and not item.get("gold") and scored:
            item["gold"] = [{"doc": doc, "pages": sorted(p for _, p, _ in scored[:2])}]
    if args.write:
        EVAL.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
