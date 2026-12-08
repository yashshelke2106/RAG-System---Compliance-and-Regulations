"""Download the evaluation corpus into data/raw/ (PDFs are NOT committed to git).

    python -m scripts.download_corpus            # download what's missing
    python -m scripts.download_corpus --force    # re-download everything

Documents (all free to download from their official sources; licences below):
  * Understanding-Deep-Learning.pdf - Simon J.D. Prince, MIT Press (CC BY-NC-ND 4.0)
  * Algorithms-Erickson.pdf         - Jeff Erickson, Algorithms (CC BY 4.0)
  * KYC-AML-Compendium.pdf          - merged: FFIEC BSA/AML Examination Manual (US
                                      government work, public domain) + FATF Recommendations
                                      + RBI Master Direction on KYC (whichever parts download)

Writes data/raw/MANIFEST.json (source URL, sha256, pages) so runs are reproducible.
Each document lists several URLs; the first that returns a valid PDF wins.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "Mozilla/5.0 (compliance-rag corpus downloader; research use)"}


def _get(url: str, timeout: int = 180, tries: int = 4) -> bytes:
    """GET with retries on throttling (429/5xx, refused connections) and transparent
    gzip decoding (the Wayback Machine sometimes serves gzip-encoded PDFs)."""
    import gzip
    import time
    import urllib.error
    import urllib.request

    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)  # noqa: S310 (fixed https URLs)
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
                data = r.read()
            return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt == tries - 1:
                raise
        wait = 15 * (attempt + 1)
        print(f"    throttled/unreachable, retrying in {wait}s")
        time.sleep(wait)
    raise RuntimeError("unreachable")


def _udl_release_urls() -> list[str]:
    """Latest Understanding Deep Learning PDF from the author's GitHub releases."""
    try:
        data = json.loads(_get("https://api.github.com/repos/udlbook/udlbook/releases?per_page=10", 30))
    except Exception as e:  # noqa: BLE001
        print(f"  (GitHub API lookup failed: {e})")
        return []
    urls = []
    for rel in data:
        for a in rel.get("assets", []):
            name = a.get("name", "")
            if name.lower().endswith(".pdf") and "understandingdeeplearning" in name.lower().replace("_", ""):
                urls.append(a["browser_download_url"])
    return urls


SOURCES: dict[str, dict] = {
    "Understanding-Deep-Learning.pdf": {
        "urls": lambda: _udl_release_urls() + [
            "https://theory2.sinp.msu.ru/lib/exe/fetch.php/ml4gamma/wdocs/understandingdeeplearning_08_28_24_c.pdf",
        ],
        "licence": "CC BY-NC-ND 4.0", "min_pages": 400,
    },
    "Algorithms-Erickson.pdf": {
        "urls": lambda: [
            "https://jeffe.cs.illinois.edu/teaching/algorithms/book/Algorithms-JeffE.pdf",
            "https://archive.org/download/Algorithms-Jeff-Erickson/Algorithms-JeffE.pdf",
        ],
        "licence": "CC BY 4.0", "min_pages": 400,
    },
    "KYC-AML-Compendium.pdf": {
        "parts": [
            {"name": "FFIEC BSA/AML Examination Manual", "min_pages": 250, "urls": [
                "https://www.ffiec.gov/bsa_aml_infobase/documents/BSA_AML_Man_2014_v2.pdf",
                "https://web.archive.org/web/20190213123515id_/https://www.ffiec.gov/bsa_aml_infobase/documents/BSA_AML_Man_2014_v2.pdf",
                "https://www.flofr.gov/sitePages/documents/69U100/FFIEC%20BSA%20AML%20Manual%20April%202020.pdf",
                "https://archive.fdic.gov/view/fdic/4074/fdic_4074_DS3.pdf",
                "https://corpora.tika.apache.org/base/docs/govdocs1/923/923279.pdf",
            ]},
            {"name": "FATF Recommendations (International Standards on Combating ML/TF)", "min_pages": 100, "urls": [
                "https://www.fatf-gafi.org/content/dam/fatf-gafi/recommendations/FATF%20Recommendations%202012.pdf.coredownload.inline.pdf",
                "https://www.fatf-gafi.org/content/dam/fatf-gafi/recommendations/FATF%20Recommendations%202012.pdf.coredownload.pdf",
                "https://web.archive.org/web/2023id_/https://www.fatf-gafi.org/content/dam/fatf-gafi/recommendations/FATF%20Recommendations%202012.pdf.coredownload.inline.pdf",
                "https://web.archive.org/web/2020id_/https://www.fatf-gafi.org/media/fatf/documents/recommendations/pdfs/FATF%20Recommendations%202012.pdf",
            ]},
            {"name": "RBI Master Direction - KYC Direction, 2016", "min_pages": 30, "urls": [
                "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/18MDKYCD8E68EB13629A4A82BE8E06E606C57E57.PDF",
                "https://web.archive.org/web/2020id_/https://rbidocs.rbi.org.in/rdocs/notification/PDFs/18MDKYCD8E68EB13629A4A82BE8E06E606C57E57.PDF",
            ]},
        ],
        "licence": "FFIEC: public domain (US government); FATF and RBI: official publications", "min_pages": 300,
    },
}


def _valid_pdf(data: bytes, min_pages: int) -> int:
    from pypdf import PdfReader

    if not data.startswith(b"%PDF"):
        return 0
    n = len(PdfReader(io.BytesIO(data)).pages)
    return n if n >= min_pages else 0


def _fetch_first(urls: list[str], min_pages: int) -> tuple[bytes, str, int]:
    for url in urls:
        try:
            print(f"  trying {url}")
            data = _get(url)
            n = _valid_pdf(data, min_pages)
            if n:
                return data, url, n
            print(f"    not a valid PDF with >= {min_pages} pages "
                  f"(got {len(data)} bytes, starts {data[:60]!r})")
        except Exception as e:  # noqa: BLE001
            print(f"    failed: {e}")
    return b"", "", 0


def main() -> int:
    from pypdf import PdfReader, PdfWriter

    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    failed = []

    for name, spec in SOURCES.items():
        out = RAW / name
        if out.exists() and not args.force:
            print(f"= {name} already present")
            continue
        print(f"+ {name}")
        if "parts" in spec:
            writer, sources = PdfWriter(), []
            for part in spec["parts"]:
                data, url, n = _fetch_first(part["urls"], part["min_pages"])
                if not data:
                    print(f"  ! could not fetch part: {part['name']}")
                    continue
                for p in PdfReader(io.BytesIO(data)).pages:
                    writer.add_page(p)
                sources.append({"part": part["name"], "url": url, "pages": n})
            buf = io.BytesIO()
            writer.write(buf)
            data, n = buf.getvalue(), len(writer.pages)
            if n < spec["min_pages"]:
                failed.append(name)
                continue
            src: object = sources
        else:
            data, url, n = _fetch_first(spec["urls"](), spec["min_pages"])
            if not data:
                failed.append(name)
                continue
            src = url
        out.write_bytes(data)
        manifest[name] = {"source": src, "pages": n, "bytes": len(data),
                          "sha256": hashlib.sha256(data).hexdigest(), "licence": spec["licence"]}
        print(f"  saved {name}: {n} pages, {len(data) / 1e6:.1f} MB")

    manifest_path.write_text(json.dumps(manifest, indent=2))
    if failed:
        print("FAILED:", failed)
        return 1
    print("Corpus ready:", {k: v["pages"] for k, v in manifest.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
