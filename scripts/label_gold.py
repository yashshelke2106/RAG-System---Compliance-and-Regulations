"""Propose gold pages for eval questions from their anchor phrases.

For each question in eval/eval_set.json with `anchors`, find pages of its `doc` (within
`page_range` if given) whose text contains ALL anchors. Matching ignores case and ALL
whitespace, so PDFs that lose spaces in extraction still match. Pages are ranked by
anchor frequency; the top candidates are printed with a snippet for human review.

    python -m scripts.label_gold            # print candidates
    python -m scripts.label_gold --write    # also fill empty `gold` with the top pages
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.rag.chunking import clean_text  # noqa: E402
from src.rag.ingest import read_pdf_pages  # noqa: E402

EVAL = ROOT / "eval" / "eval_set.json"


def squash(s: str) -> str:
    return re.sub(r"\s+", "", s.lower().replace("‐", "-").replace("–", "-"))


def snippet(text: str, anchor: str, width: int = 220) -> str:
    rx = re.compile(r"\s*".join(map(re.escape, anchor.replace(" ", ""))), re.I)
    m = rx.search(text)
    if not m:
        return text[:width].replace("\n", " ")
    a = max(0, m.start() - 80)
    return text[a:a + width].replace("\n", " ")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--top", type=int, default=4)
    args = ap.parse_args()
    data = json.loads(EVAL.read_text(encoding="utf-8"))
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
