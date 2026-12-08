from src.rag.chunking import PageText, _split_with_overlap, boilerplate_lines, chunk_pages, clean_text, heading_of


def test_section_detection_and_pages():
    pages = [
        PageText(1, "1 Purpose\nThis is the purpose section.\n2 Scope\nScope text here."),
        PageText(2, "4.2 EDD Measures\nSenior management approval is required."),
    ]
    chunks = chunk_pages(pages, chunk_size=900, chunk_overlap=100)
    labels = {c["section"] for c in chunks}
    assert {"§1", "§2", "§4.2"} <= labels
    edd = [c for c in chunks if c["section"] == "§4.2"][0]
    assert edd["page"] == 2 and edd["page_end"] == 2


def test_overlap_splits_long_text():
    text = "Sentence. " * 400
    pieces = _split_with_overlap(text, size=900, overlap=150)
    assert len(pieces) > 1 and all(len(p) <= 950 for _, p in pieces)
    assert pieces[1][0] < pieces[0][0] + len(pieces[0][1])        # windows overlap


def test_short_text_single_chunk():
    assert _split_with_overlap("short text", 900, 150) == [(0, "short text")]


def test_multi_page_section_gets_correct_page_span():
    body = "Lorem ipsum dolor sit amet. " * 40                      # ~1100 chars per page
    pages = [PageText(10, "3.1 Dynamic Programming\n" + body), PageText(11, body), PageText(12, body)]
    chunks = chunk_pages(pages, chunk_size=900, chunk_overlap=100)
    assert chunks[0]["page"] == 10 and chunks[-1]["page_end"] == 12
    assert any(c["page"] == 11 for c in chunks)                     # not all stamped with page 10


def test_glyph_cleanup_and_toc_lines():
    raw = "/one.oldstyle. R/E.c2sc/C.c2sc/U.c2sc/R.c2sc/S.c2sc/I.c2sc/O.c2sc/N.c2sc\nIntro .......... 12\nText"
    assert clean_text(raw) == "1. RECURSION\nText"


def test_headings_reject_equations_and_accept_titles():
    assert heading_of("4.1 Composing neural networks") == "§4.1 Composing neural networks"
    assert heading_of("10. Customer due diligence *") == "§10 Customer due diligence"
    assert heading_of("Suspicious Activity Reporting — Overview") == "Suspicious Activity Reporting — Overview"
    for not_heading in ("5 + 1)/2 ≈1.61803 is the so-called golden ratio",
                        "3 1 4 1 5 9 2 6", "8 ? The actual mergesort", "0 if i >k", "12 25 percent of shares"):
        assert heading_of(not_heading) is None, not_heading


def test_running_headers_removed():
    pages = [PageText(i, f"FFIEC BSA/AML Examination Manual {i} 2/27/2015.V2\nUnique content {i} here.")
             for i in range(1, 30)]
    assert any("FFIEC" in line for line in boilerplate_lines(pages))
    chunks = chunk_pages(pages, 900, 100)
    assert all("Examination Manual" not in c["text"] for c in chunks)


def test_running_heads_are_not_headings():
    assert heading_of("8.4 Double descent 129") is None
    names = [f"Topic {chr(65 + i)}{chr(97 + i)}" for i in range(29)]       # distinct real titles
    pages = [PageText(i, f"3. DYNAMIC PROGRAMMING\n3.{i} {names[i - 1]}\nBody text {i}.") for i in range(1, 30)]
    labels = {c["section"] for c in chunk_pages(pages, 900, 100)}
    assert "§3" not in labels and "§3.5" in labels
