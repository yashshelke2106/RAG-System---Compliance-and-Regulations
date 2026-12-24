from src.rag.citations import (
    build_citations,
    filter_to_used,
    passage_citations,
    split_sentences,
    strip_invalid_markers,
    support_score,
    used_markers,
    verify_citations,
)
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


def test_marker_after_the_full_stop_belongs_to_the_sentence_before_it():
    """97 of 99 real answers were written this way, and every check used to skip them."""
    scored = [_sc("§6", 2, "Records shall be retained for a minimum of five years."),
              _sc("§7", 3, "Suspicious transactions must be reported within 30 days.")]
    answer = "Records are retained for five years. [1] Suspicious transactions must be reported within 30 days. [2]"
    assert split_sentences(answer) == ["Records are retained for five years. [1]",
                                       "Suspicious transactions must be reported within 30 days. [2]"]
    assert verify_citations(answer, scored, threshold=0.5).status == "verified"
    wrong = verify_citations("Records are destroyed by the customer immediately. [1]", scored, threshold=0.5)
    assert wrong.unsupported and not wrong.uncited_sentences


def test_sentences_are_not_split_at_abbreviations_or_a_bare_yes():
    one = ["U.S. banks may accept documents, e.g. passports, under Sec. 326. [1]", "Cash above Rs. 50,000 needs a PAN [1].",
           "Yes. Banks must verify the customer. [1]", "Rule No. 81 applies to banks. [1]"]
    assert [split_sentences(a) for a in one] == [[a] for a in one]
    assert len(split_sentences("Verify identity [1]. Keep records [2]. Then report")) == 3


def test_citation_quotes_what_carries_the_claim_in_reading_order():
    text = "(a) identify PEPs with suitable systems; (b) obtain approval from senior management within 30 days; (c) keep a file."
    c = Chunk("c", text, "d.pdf", "D", "Foreign Correspondent Account Recordkeeping, Reporting, and Due Diligence — Overv"[:80], 3,
              heading="Part 2 › Foreign Correspondent Account Recordkeeping, Reporting, and Due Diligence — Overview")
    cite = build_citations([ScoredChunk(c, 0.9)], "Senior management must approve within 30 days, and systems must identify PEPs [1].")[0]
    assert cite.quote.startswith("(b)") and [q[:3] for q in cite.quotes] == ["(a)", "(b)"]
    assert cite.section.endswith("— Overview") and cite.source.endswith("— Overview, page 3")


def test_a_list_number_is_not_a_sentence():
    answer = "Take these steps:\n1. Verify identity [1].\n2. Keep records. [2]"
    assert split_sentences(answer) == ["Take these steps:\n1. Verify identity [1].", "2. Keep records. [2]"]


def test_a_sentence_citing_several_passages_is_checked_against_all_of_them():
    scored = [_sc("§1", 1, "US banks file a currency report above $10,000."), _sc("§2", 2, "In India the limit is rupees ten lakh.")]
    both = "US banks file a currency report above $10,000 while in India the limit is rupees ten lakh [1][2]."
    assert verify_citations(both, scored, threshold=0.8).status == "verified"
    assert verify_citations(both.replace("[1][2]", "[2]"), scored, threshold=0.8).unsupported


def test_naming_the_source_is_supported_by_its_title():
    scored = [_sc("§16", 2, "The bank shall frame a policy.", doc="RBI Directions, 2025")]
    assert verify_citations("Under the RBI Directions, 2025, the bank shall frame a policy [1].", scored, 0.9).status == "verified"


def test_quote_shows_the_words_the_answer_rests_on():
    """It used to be the first 240 characters, which often stopped just before the point."""
    rule = "the QR code generation date is not older than three working days from the date of the video process."
    text = "(vii) The bank shall redact the Aadhaar number in terms of paragraph 23. " * 5 + f"(viii) The bank shall ensure that {rule} " \
        + "(ix) Other duties follow here and are not related to this. " * 6
    scored = [_sc("§26", 33, "Something short."), _sc("§27", 34, text)]
    answer = "The QR code may be no older than three working days [2]."
    quote = build_citations(scored, answer)[1].snippet
    assert rule in quote and quote.startswith("… (viii)") and quote.endswith(" …") and len(quote) < 330
    assert build_citations(scored, answer)[0].snippet == "Something short."
    assert build_citations(scored)[1].snippet.startswith("(vii)")          # not cited: the start of the passage


def test_quote_covers_the_uncited_sentence_before_the_marker():
    text = "(e) Other rules on proof of address come first and take up some room here, so that the passage is long. " * 2 \
        + "Aadhaar number is not mandatory for purposes of KYC. However, a customer who wants a subsidy under a notified " \
        "scheme shall provide the Aadhaar number to the bank. In other cases customers may provide it voluntarily. " \
        + "The bank shall also follow the instructions of the authority in this regard as issued from time to time. " * 2
    answer = "No. An Aadhaar number is not mandatory for KYC. However, a customer who wants a subsidy must provide it to the bank [1]."
    assert build_citations([_sc("§23", 28, text)], answer)[0].snippet.startswith("… Aadhaar number is not mandatory")


def test_a_sentence_that_announces_a_list_brings_its_items_along():
    text = ("42. Every branch keeps a register of accounts. A small account has the following limits: "
            "(1) credits in a year stay under one lakh; (2) the balance stays under 50,000. The branch manager signs the form.")
    asked = []

    def relevance(question, parts):
        asked.extend(parts)
        return [5.0 if "following limits" in p else 1.0 if "register" in p else 0.0 for p in parts]
    cite, = passage_citations("What are the limits?", [_sc("28", 36, text)], relevance)
    assert cite.quote == "A small account has the following limits:"
    assert cite.quotes == ["42. Every branch keeps a register of accounts.", cite.quote,
                           "(1) credits in a year stay under one lakh;", "(2) the balance stays under 50,000."]
    assert "42." not in asked and all(q in text for q in cite.quotes)          # the page viewer looks these words up
