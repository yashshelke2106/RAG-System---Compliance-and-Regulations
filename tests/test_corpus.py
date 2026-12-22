"""The eval's gold pages must point into the corpus that download_corpus.py builds."""
import io
import json

from pypdf import PdfWriter

from scripts import download_corpus as dc
from src.rag.config import ROOT


def _pdf(n):
    w, buf = PdfWriter(), io.BytesIO()
    for _ in range(n):
        w.add_blank_page(100, 100)
    w.write(buf)
    return buf.getvalue()


def test_part_with_wrong_page_count_is_rejected(monkeypatch):
    monkeypatch.setattr(dc, "_get", lambda url, *a: _pdf(3 if url == "other-edition" else 5))
    data, url, n = dc._fetch_first(["other-edition", "right"], 1, pages=5)
    assert (url, n) == ("right", 5)


def test_repealed_rbi_direction_is_gone_and_labels_fall_in_the_new_part():
    parts = dc.SOURCES["KYC-AML-Compendium.pdf"]["parts"]
    assert "2025" in parts[-1]["name"] and not any("18MDKYC" in u for p in parts for u in p["urls"])
    start = sum(p["pages"] for p in parts[:-1])
    items = json.loads((ROOT / "eval" / "eval_set.json").read_text(encoding="utf-8"))["in_corpus"]
    rbi = [i for i in items if i.get("source") == "rbi"]
    assert len(rbi) > 15
    assert all(start < p <= start + 103 for i in rbi for g in i["gold"] for p in g["pages"])


def test_old_copy_is_replaced_when_sources_change(tmp_path, monkeypatch):
    name = "KYC-AML-Compendium.pdf"
    monkeypatch.setattr(dc, "RAW", tmp_path)
    monkeypatch.setattr(dc, "SOURCES", {name: {"revision": 2, "min_pages": 2, "licence": "x", "parts": [
        {"name": "a", "pages": 2, "urls": ["u"]},
        {"name": "rbi", "min_pages": 1, "edition": "old", "sha256": "0", "urls": ["u"]}]}})
    monkeypatch.setattr(dc, "_get", lambda *a: _pdf(2))
    monkeypatch.setattr("sys.argv", ["x"])
    (tmp_path / name).write_bytes(b"repealed")
    (tmp_path / "MANIFEST.json").write_text(json.dumps({name: {"pages": 1}}))
    assert dc.main() == 0
    m = json.loads((tmp_path / "MANIFEST.json").read_text())[name]
    assert m["pages"] == 4 and m["source"][1]["edition"].startswith("CHANGED")
    stamp = (tmp_path / name).stat().st_mtime_ns
    assert dc.main() == 0 and (tmp_path / name).stat().st_mtime_ns == stamp      # now up to date
