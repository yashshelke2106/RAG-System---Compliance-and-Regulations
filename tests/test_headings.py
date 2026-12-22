"""Section labels end up in citations, so a wrong one sends the reader to the wrong rule.
Each case is a layout from the real corpus that was labelled wrongly at some point."""
import json

from src.rag import ingest
from src.rag.chunking import PageText, chunk_pages
from src.rag.headings import Outline, heading_of, join_split_headings


def labels(*pages: str) -> list[tuple[str, str]]:
    """[(section, text)] for pages given as text."""
    return [(c["section"], c["text"]) for c in chunk_pages([PageText(i, p) for i, p in enumerate(pages, 1)], 900, 150)]


def test_number_and_title_on_separate_lines():
    """FATF: all 40 Recommendations used to end up in one section."""
    got = labels("9.\nFinancial institution secrecy laws\nCountries should ensure that secrecy laws do not inhibit.\n"
                 "10.\nCustomer due diligence *\nFinancial institutions should be prohibited from keeping anonymous accounts.")
    assert [s for s, _ in got] == ["§9", "§10"]
    assert got[1][1].startswith("10. Customer due diligence")


def test_numbered_sentence_that_wraps_is_not_a_heading():
    lines = [(1, "1."), (1, "If, during the course of the customer relationship, or when conducting"),
             (1, "occasional transactions, a financial institution suspects money laundering")]
    assert join_split_headings(lines) == lines


def test_steps_and_footnotes_stay_inside_a_named_section():
    title = "Suspicious Activity Reporting — Examination Procedures"
    got = labels(f"{title}\nObjective. Assess the bank's policies.\n1. Review Policies\nDetermine whether they are adequate.\n"
                 "15 Id.\n310 Refer to Appendix G", f"{title}\nThe examiner continues here.")
    assert {s for s, _ in got} == {title}
    assert " ".join(t for _, t in got).count(title) == 1          # the running head on page 2 is not repeated


def test_interpretive_notes_and_appendices():
    got = labels("INTERPRETIVE NOTE TO RECOMMENDATION 10\n(CUSTOMER DUE DILIGENCE)\n1.\nIf there is a suspicion, then act.",
                 "Appendix G: Structuring\nStructuring transactions to evade reporting is a crime.\nSee also\n"
                 "Appendix F\nfor red flags.")
    assert [s for s, _ in got] == ["Interpretive Note to Recommendation 10", "Appendix G: Structuring"]


def test_rbi_paragraphs_are_the_sections_and_run_on_through_chapters():
    chunks = chunk_pages([PageText(1, "Chapter V – Customer Identification\n21. The bank shall undertake identification.\n"
                                      "22. For verifying identity the bank may rely on a third party.\n"
                                      "3. Inserted by the circular dated June 12.\n"
                                      "Chapter VI – Customer Due Diligence\n23. For undertaking CDD the bank shall obtain:\n"
                                      "(a) the Aadhaar number")], 900, 150)
    assert [c["section"] for c in chunks] == ["§21", "§22", "§23"]
    assert "Inserted by the circular" in chunks[1]["text"]         # a footnote stays with the paragraph above it
    assert chunks[2]["heading"].startswith("Chapter VI – Customer Due Diligence › §23")
    assert chunks[2]["text"].startswith("Chapter VI – Customer Due Diligence 23.")       # no heading-only chunk


def test_annex_paragraphs_keep_the_annex_name():
    got = labels("Annex – II\nF.No.P - 12011/14/2022\nGovernment of India\n1.1 The Director shall be the Chief Nodal Officer.\n"
                 "1.2 The CNO may be contacted by email.\n9.9 Not in sequence")
    assert [s for s, _ in got] == ["Annex II", "Annex II §1.1", "Annex II §1.2"]


def test_lists_inside_a_section_do_not_start_new_ones():
    got = labels("1.4\nMergesort\nMergesort is a recursive algorithm.\n1. Divide the input array into two subarrays\n"
                 "of equal size.\n2. Recursively mergesort each half of the array\nand stop.\n1.5\nQuicksort\nAnother one.")
    assert [s for s, _ in got] == ["§1.4", "§1.5"]


def test_book_running_heads_and_chapter_titles():
    pages = ["Chapter 5\nLoss functions\nThe last chapters described regression.\n5.1\nMaximum likelihood\nWe develop a recipe.",
             "5.1\nMaximum likelihood\n57\nThe text goes on here.", "58\n5\nLoss functions\nAnd it goes on here."]
    chunks = chunk_pages([PageText(i, p) for i, p in enumerate(pages, 70)], 900, 150)
    assert [c["section"] for c in chunks] == ["Chapter 5", "§5.1"]
    assert chunks[1]["heading"] == "Chapter 5 – Loss functions › §5.1 Maximum likelihood"
    assert "57" not in chunks[1]["text"] and "58" not in chunks[1]["text"]


def test_contents_and_index_pages_are_not_searchable():
    contents = "\n".join(f"Topic {i} ............ {i}" for i in range(8)) + "\nCustomer Risk Versus Due Diligence and"
    got = labels(contents, "Chapter I – Preliminary\n1. The bank shall verify identity.", "Index\nverification, 12\nidentity, 14")
    assert len(got) == 1 and "verify identity" in got[0][1]


def test_text_that_only_looks_like_a_page_header_is_kept():
    """A rule ending in a number was deleted as if it were "8.4 Double descent 129"."""
    body = ["Intro line one.", "Intro line two.", "12. Banks shall file the report within 15", "days of the transaction.",
            "More text.", "And more.", "The end."]
    assert "within 15 days" in " ".join(t for _, t in labels("\n".join(body)))


def test_headings_repeated_in_a_table_of_contents_are_ignored():
    outline = Outline()
    assert outline.read("Chapter III- Customer Acceptance policy……………………….21") == "text"
    assert heading_of("Chapter III – Customer Acceptance Policy") == "Chapter III – Customer Acceptance Policy"


def test_merged_pdf_is_cited_as_the_publications_inside_it(tmp_path, monkeypatch):
    pdf = tmp_path / "Compendium.pdf"
    pdf.write_bytes(b"%PDF")
    (tmp_path / "MANIFEST.json").write_text(json.dumps({"Compendium.pdf": {"source": [
        {"part": "US Manual", "pages": 2}, {"part": "RBI Directions, 2025", "pages": 2}]}}))
    pages = [PageText(1, "Wire Transfers — Overview\nBanks must keep records."), PageText(2, "Keep them for five years."),
             PageText(3, "Chapter I – Preliminary\n1. The bank shall verify identity."), PageText(4, "2. The bank shall keep records.")]
    monkeypatch.setattr(ingest, "read_pdf_pages", lambda path: pages)
    us, rbi1, rbi2 = ingest.ingest_pdf(pdf, acl={"documents": {"default": ["*"]}})
    assert us.citation() == "US Manual Wire Transfers — Overview, pages 1–2"
    assert rbi2.citation() == "RBI Directions, 2025 §2, page 2"
    assert (rbi2.page, rbi2.doc_id) == (4, "Compendium.pdf")       # where it is in the file, for the eval's labels
    assert rbi1.section == "§1"                                    # not a continuation of the US manual's last section

    pages.append(PageText(5, "An extra page: the manifest no longer describes this file."))
    assert {c.doc_title for c in ingest.ingest_pdf(pdf, acl={"documents": {"default": ["*"]}})} == {"Compendium"}
