import pytest

from src.rag.quantities import quantities, ungrounded

CASES = [   # source, answer, figures that must be reported as ungrounded
    ("File a CTR for cash above $10,000.", "File a CTR above $10,000,000 [1].", [10_000_000]),
    ("Threshold is Rs 50,000.", "Threshold is Rs 50 [1].", [50]),
    ("Keep records for five years.", "Keep records for forty years [1].", [40]),
    ("Keep records for five years.", "Keep records for 5 months [1].", [5]),
    ("File within 30 business days.", "File within 30 calendar days [1].", [30]),
    ("Fines reach USD 500,000.", "Fines reach Rs 500,000 [1].", [500_000]),
    ("10. Record keeping. Keep them for five years.", "Keep them for 10 years [1].", [10]),
    # faithful answers that the old check blocked or that must keep passing
    ("Records are kept for twenty-five years.", "Kept for 25 years [1].", []),
    ("Reports are due in forty days.", "Due in 40 days [1].", []),
    ("Banks must verify identity.", "This is one of the duties of banks [1].", []),
    ("Credits shall not exceed Rupees Two Lakh.", "Credits stay under Rs 2,00,000 [1].", []),
    ("Fines up to $500,000.", "Fines up to five hundred thousand dollars [1].", []),
    ("Within thirty (30) calendar days.", "Within 30 days [1].", []),
    ("Reviewed every 12 months.", "Reviewed every year; that is one year [1].", []),
    ("Retain for five to ten years.", "Retain for at least 5 years [1].", []),
    ("A threshold no higher than USD/EUR 1 000.", "At most USD 1,000 [1].", []),
    ("A threshold no higher than USD/EUR 1 000.", "At most USD 1 [1].", [1]),
    ("Occasional transactions above USD/EUR 15,000.", "Transactions above EUR 15,000 [1].", []),
]


@pytest.mark.parametrize("source,answer,expected", CASES)
def test_grounding(source, answer, expected):
    assert ungrounded(answer, source) == expected


def test_indian_and_western_separators_agree():
    assert quantities("Rs 10,00,000")[0].value == quantities("INR 1,000,000")[0].value == 1_000_000
    assert quantities("1.5 crore")[0].value == 15_000_000


def test_identifiers_and_references_are_not_figures():
    assert quantities("SHA256, §4.2.1, section 12, 1.2.3, page 9, 4maintain [3]") == []
