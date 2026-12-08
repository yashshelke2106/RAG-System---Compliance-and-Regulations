"""Print what the parser sees in each PDF: page count, repeated header/footer lines,
heading candidates and sample page text. Used to tune chunking for a new corpus."""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rag.chunking import SECTION_RE  # noqa: E402
from src.rag.ingest import read_pdf_pages  # noqa: E402


def main() -> None:
    for pdf in sorted((Path(__file__).resolve().parents[1] / "data" / "raw").glob("*.pdf")):
        pages = read_pdf_pages(pdf)
        chars = [len(p.text) for p in pages]
        print(f"\n======== {pdf.name}: {len(pages)} pages, {sum(chars):,} chars, "
              f"empty pages {sum(c < 50 for c in chars)}")
        norm = Counter()
        for p in pages:
            for line in {re.sub(r"\d+", "#", ln.strip()) for ln in p.text.splitlines() if ln.strip()}:
                norm[line] += 1
        print("-- lines repeated on >= 5% of pages (headers/footers):")
        for line, n in norm.most_common(25):
            if n >= 0.05 * len(pages):
                print(f"   {n:5d}  {line[:100]}")
        heads = [(p.page, ln.strip()) for p in pages for ln in p.text.splitlines() if SECTION_RE.match(ln)]
        print(f"-- current SECTION_RE matches: {len(heads)}; sample:")
        step = max(1, len(heads) // 40)
        for pg, ln in heads[::step][:40]:
            print(f"   p{pg:4d}  {ln[:100]}")
        for frac in (0.02, 0.1, 0.3, 0.5, 0.7, 0.9):
            p = pages[int(frac * (len(pages) - 1))]
            print(f"-- page {p.page} raw text (first 700 chars):")
            print("   " + p.text[:700].replace("\n", "\n   "))


if __name__ == "__main__":
    main()
