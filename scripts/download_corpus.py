"""Download the evaluation corpus into data/raw/ (PDFs are NOT committed to git).

    python -m scripts.download_corpus            # download what's missing
    python -m scripts.download_corpus --force    # re-download everything

Documents (all free to download from their official sources; licences below):
  * Understanding-Deep-Learning.pdf - Simon J.D. Prince, MIT Press (CC BY-NC-ND 4.0)
  * Algorithms-Erickson.pdf         - Jeff Erickson, Algorithms (CC BY 4.0)
  * KYC-AML-Compendium.pdf          - merged: FFIEC BSA/AML Examination Manual (US
                                      government work, public domain) + FATF Recommendations (Oct 2025)
                                      + RBI (Commercial Banks - KYC) Directions, 2025, as
                                      amended up to 27 Nov 2026

Writes data/raw/MANIFEST.json (source URL, sha256, pages) so runs are reproducible.
Each document lists several URLs; the first that returns a valid PDF wins.

The compendium's parts are pinned to an exact page count, because the eval's gold labels
are page numbers in the merged file. RBI overwrites its PDF at the same URL whenever it
amends the Directions, so that part is pinned by sha256 too: a new edition is still
downloaded, but flagged so the affected gold labels get reviewed.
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
LOCAL = RAW.parent / "sources"      # PDFs saved by hand; see _from_folder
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
        "revision": 2,      # bump when the sources change, so existing copies are replaced
        "parts": [
            {"name": "FFIEC BSA/AML Examination Manual", "pages": 442, "urls": [
                "https://www.ffiec.gov/bsa_aml_infobase/documents/BSA_AML_Man_2014_v2.pdf",
                "https://web.archive.org/web/20190213123515id_/https://www.ffiec.gov/bsa_aml_infobase/documents/BSA_AML_Man_2014_v2.pdf",
                "https://www.flofr.gov/sitePages/documents/69U100/FFIEC%20BSA%20AML%20Manual%20April%202020.pdf",
                "https://archive.fdic.gov/view/fdic/4074/fdic_4074_DS3.pdf",
                "https://corpora.tika.apache.org/base/docs/govdocs1/923/923279.pdf",
            ]},
            {"name": "FATF Recommendations (International Standards on Combating ML/TF)", "pages": 152,
             "edition": "updated October 2025",
             "sha256": "ba862e1f095bceac22ab9a48863e6e8238016a2ebd61c71718febb5c29c285ab", "urls": [
                "https://www.fatf-gafi.org/content/dam/fatf-gafi/recommendations/FATF%20Recommendations%202012.pdf.coredownload.inline.pdf",
                "https://www.fatf-gafi.org/content/dam/fatf-gafi/recommendations/FATF%20Recommendations%202012.pdf.coredownload.pdf",
                "https://web.archive.org/web/2026id_/https://www.fatf-gafi.org/content/dam/fatf-gafi/recommendations/FATF%20Recommendations%202012.pdf.coredownload.inline.pdf",
            ]},
            # Last part on purpose: an amendment that changes its length can't shift the others.
            {"name": "RBI (Commercial Banks - Know Your Customer) Directions, 2025", "min_pages": 80,
             "edition": "updated as on 2026-11-27", "local": "RBI-KYC-Directions-2025.pdf",
             "sha256": "46497f592533f837676089c4f223cc6d8e803c4fa06bd09b74bd7a41022bcb3b", "urls": [
                "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/169MD.PDF",
                "https://web.archive.org/web/2026id_/https://rbidocs.rbi.org.in/rdocs/notification/PDFs/169MD.PDF",
            ]},
        ],
        "licence": "FFIEC: public domain (US government); FATF and RBI: official publications", "min_pages": 300,
    },
}


def _valid_pdf(data: bytes, min_pages: int, pages: int | None = None) -> int:
    from pypdf import PdfReader

    if not data.startswith(b"%PDF"):
        return 0
    n = len(PdfReader(io.BytesIO(data)).pages)
    return n if (n == pages if pages else n >= min_pages) else 0


def _from_folder(part: dict) -> tuple[bytes, str, int]:
    """A copy the user downloaded in a browser, for sites that turn scripts away."""
    path = LOCAL / part.get("local", "")
    if "local" not in part or not path.is_file():
        return b"", "", 0
    data = path.read_bytes()
    n = _valid_pdf(data, part.get("min_pages", 1), part.get("pages"))
    print(f"  using {path.relative_to(LOCAL.parent.parent)}" if n else f"  ! {path.name} is not the expected PDF")
    return (data, part["urls"][0], n) if n else (b"", "", 0)


def _fetch_first(urls: list[str], min_pages: int, pages: int | None = None) -> tuple[bytes, str, int]:
    for url in urls:
        try:
            print(f"  trying {url}")
            data = _get(url)
            n = _valid_pdf(data, min_pages, pages)
            if n:
                return data, url, n
            print(f"    not a valid PDF with {pages or f'>= {min_pages}'} pages "
                  f"(got {len(data)} bytes, starts {data[:60]!r})")
        except Exception as e:  # noqa: BLE001
            print(f"    failed: {e}")
    return b"", "", 0


def main() -> int:
    from pypdf import PdfReader, PdfWriter

    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-partial", action="store_true",
                    help="accept a compendium without its last part (RBI). The eval then skips, and lists, the "
                         "questions that need it. For CI: RBI's site doesn't serve the PDF to GitHub's servers.")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    failed = []

    for name, spec in SOURCES.items():
        out = RAW / name
        current = manifest.get(name, {}).get("revision", 1) == spec.get("revision", 1)
        complete = args.allow_partial or not manifest.get(name, {}).get("missing")
        if out.exists() and current and complete and not args.force:
            print(f"= {name} already present")
            continue
        print(f"+ {name}")
        if "parts" in spec:
            writer, sources, missing = PdfWriter(), [], []
            for part in spec["parts"]:
                data, url, n = _from_folder(part)
                if not data:
                    data, url, n = _fetch_first(part["urls"], part.get("min_pages", 1), part.get("pages"))
                if not data:
                    print(f"  ! could not fetch part: {part['name']}")
                    if "local" in part:
                        print(f"    Open {part['urls'][0]} in a browser, save it as\n    {LOCAL / part['local']}\n"
                              "    and run this command again.")
                    missing.append(part["name"])
                    continue
                for p in PdfReader(io.BytesIO(data)).pages:
                    writer.add_page(p)
                sha = hashlib.sha256(data).hexdigest()
                entry = {"part": part["name"], "url": url, "pages": n, "sha256": sha}
                if part.get("sha256") == sha:
                    entry["edition"] = part["edition"]
                elif "sha256" in part:
                    entry["edition"] = "CHANGED since labelling"
                    print(f"  ! {part['name']} is a different edition from the one the eval was labelled on "
                          f"({part['edition']}). Review its gold pages in eval/eval_set.json.")
                sources.append(entry)
            buf = io.BytesIO()
            writer.write(buf)
            data, n = buf.getvalue(), len(writer.pages)
            # A missing part shifts the gold pages of everything after it, so only the last may be absent.
            only_last = missing == [spec["parts"][-1]["name"]]
            if (missing and not (args.allow_partial and only_last)) or n < spec["min_pages"]:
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
                          "sha256": hashlib.sha256(data).hexdigest(), "licence": spec["licence"],
                          "revision": spec.get("revision", 1), "missing": missing if "parts" in spec else []}
        print(f"  saved {name}: {n} pages, {len(data) / 1e6:.1f} MB")

    manifest_path.write_text(json.dumps(manifest, indent=2))
    if failed:
        print("FAILED:", failed)
        return 1
    print("Corpus ready:", {k: v["pages"] for k, v in manifest.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
