from src.rag.citations import (build_citations, filter_to_used, strip_invalid_markers,
                               support_score, used_markers, verify_citations)
from src.rag.schemas import Chunk, ScoredChunk


def _sc(section, page, text="Some passage text about due diligence.", doc="AML Policy"):
    return ScoredChunk(chunk=Chunk("id1", text, "AML.pdf", doc, section, page), score=0.9)


def test_citation_format():
    ch = Chunk("x", "t", "AML-Policy.pdf", "AML Policy", "§4.2", 3)
    assert ch.citation() == "AML Policy §4.2, page 3"


def test_build_and_filter_citations():
    cites = build_citations([_sc("§4.1", 2), _sc("§4.2", 2)])
    assert cites[0].marker == "[1]" and cites[1].marker == "[2]"
    kept = filter_to_used("The rule is X [2].", cites)
    assert len(kept) == 1 and kept[0].marker == "[2]"


def test_filter_no_longer_falls_back_to_all():
    cites = build_citations([_sc("§4.1", 2)])
    assert filter_to_used("No markers here.", cites) == []


def test_used_markers():
    assert used_markers("foo [1] bar [3] baz [1]") == {1, 3}


def test_verify_flags_invalid_uncited_and_unsupported():
    scored = [_sc("§5", 2, "Employees must report suspicious activity within 24 hours of detection.")]
    answer = ("Suspicious activity must be reported within 24 hours [1]. "
              "Penalties reach ten million dollars [1]. Tipping off is fine [7]. Also this.")
    r = verify_citations(answer, scored, threshold=0.5)
    assert r.status == "partial"
    assert r.invalid_markers == [7]
    assert any("Penalties" in u["sentence"] for u in r.unsupported)
    assert "Also this." in r.uncited_sentences


def test_verified_status():
    scored = [_sc("§6", 2, "Records shall be retained for a minimum of five years.")]
    r = verify_citations("Records are retained for five years [1].", scored, threshold=0.5)
    assert r.status == "verified"


def test_support_score_and_strip():
    assert support_score("retained five years", "records retained for five years") == 1.0
    assert strip_invalid_markers("A [1]. B [9].", 2) == "A [1]. B ."
