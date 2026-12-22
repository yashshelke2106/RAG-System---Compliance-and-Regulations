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


def _two_parts(tmp_path, monkeypatch, get, *argv):
    name = "K.pdf"
    monkeypatch.setattr(dc, "RAW", tmp_path / "raw")
    monkeypatch.setattr(dc, "LOCAL", tmp_path / "data" / "sources")
    monkeypatch.setattr(dc, "SOURCES", {name: {"min_pages": 2, "licence": "x", "parts": [
        {"name": "a", "pages": 2, "urls": ["a"]},
        {"name": "rbi", "min_pages": 1, "edition": "e", "sha256": "0", "local": "rbi.pdf", "urls": ["rbi"]}]}})
    monkeypatch.setattr(dc, "_get", get)
    monkeypatch.setattr("sys.argv", ["x", *argv])
    return tmp_path / "raw" / "MANIFEST.json", name


def test_missing_last_part_needs_an_explicit_flag(tmp_path, monkeypatch):
    def get(url, *a):
        return _pdf(2) if url == "a" else b"<!DOCTYPE html>"
    _two_parts(tmp_path, monkeypatch, get)
    assert dc.main() == 1
    path, name = _two_parts(tmp_path, monkeypatch, get, "--allow-partial")
    assert dc.main() == 0 and json.loads(path.read_text())[name]["missing"] == ["rbi"]
    # a copy saved by hand completes it, without the flag
    (tmp_path / "data" / "sources").mkdir(parents=True)
    (tmp_path / "data" / "sources" / "rbi.pdf").write_bytes(_pdf(3))
    _two_parts(tmp_path, monkeypatch, get)
    assert dc.main() == 0
    m = json.loads(path.read_text())[name]
    assert m["missing"] == [] and m["pages"] == 5


def test_missing_first_part_is_never_accepted(tmp_path, monkeypatch):
    _two_parts(tmp_path, monkeypatch, lambda url, *a: _pdf(4) if url == "rbi" else b"no", "--allow-partial")
    assert dc.main() == 1


def test_partial_corpus_drops_and_reports_its_questions(tmp_path, monkeypatch):
    from eval import evaluate as ev

    monkeypatch.setattr(ev, "EVAL", json.loads(json.dumps(ev.EVAL)))
    m = tmp_path / "MANIFEST.json"
    m.write_text(json.dumps({"KYC-AML-Compendium.pdf": {"pages": 594, "missing": ["rbi"]}}))
    dropped = ev.drop_questions_without_source(m)
    left = ev.EVAL["in_corpus"]
    assert {"kyc-11", "kyc-28", "kyc-44"} <= set(dropped) and len([d for d in dropped if d[:2] != "ho"]) + len(left) == 68
    assert "ho-25" in dropped and not any(i["source"] == "rbi" for i in ev.EVAL["held_out"]["in_corpus"])
    assert not any(i.get("source") == "rbi" for i in left)
    assert all(c["id"] in {i["id"] for i in left} for c in ev.EVAL["judge_calibration"]["cases"])
    m.write_text(json.dumps({"KYC-AML-Compendium.pdf": {"pages": 697, "missing": []}}))
    assert ev.drop_questions_without_source(m) == []


def test_every_source_except_rbi_is_pinned_to_one_edition():
    for name, spec in dc.SOURCES.items():
        for part in spec.get("parts", [spec]):
            assert "pages" in part or "sha256" in part, name
    labels = json.loads((ROOT / "eval" / "eval_set.json").read_text(encoding="utf-8"))["in_corpus"]
    for i in labels:
        limit = dc.SOURCES[i["doc"]].get("pages", 697)
        assert all(p <= limit for g in i["gold"] for p in g["pages"]), i["id"]
