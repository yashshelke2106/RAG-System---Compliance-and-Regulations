import pytest

from src.rag import pipeline as pipeline_mod
from src.rag.citations import verify_citations
from src.rag.pipeline import RAGPipeline
from src.rag.polarity import duty_conflict
from src.rag.schemas import Chunk, ScoredChunk
from tests.conftest import FakeRetriever, fake_gen

P = "Banks must file the report within 30 days but must not notify the customer."
NO_BANK = ("Prohibition of SAR Disclosure No bank, and no director, officer, employee, or agent of a bank that reports a "
           "suspicious transaction may notify any person involved in the transaction that the transaction has been reported.")
OTP = ("However, if the customer does not have their own mobile number, the bank may use the mobile number of their family / "
       "relatives / known persons for this purpose and shall clearly mention it in the CAF. The mobile number of the "
       "authorised officer registered with the bank shall not be used for customer signature.")
TIP_OFF = ("Where the bank forms a suspicion of money laundering, and it reasonably believes that performing the CDD process will "
           "tip-off the customer, it shall not pursue the CDD process, and instead file an STR with FIU-IND.")
OFAC = "Prohibit or reject unlicensed trade and financial transactions with specified countries, entities, and individuals."
DE_MINIMIS = ("Countries may also adopt a de minimis threshold (no higher than USD/EUR 1 000), for domestic payments or value "
              "transfers.")
REVERSED = [
    ("Banks must not open anonymous accounts.", "Banks must open anonymous accounts."),
    ("A bank may disclose the SAR to FinCEN.", "A bank must not disclose the SAR to FinCEN."),
    (P, "Banks must notify the customer."),
    ("No bank shall open an anonymous account.", "A bank may open an anonymous account."),
    ("Periodic updation is not required for low risk customers.",
     "Periodic updation is required for low risk customers."),
    ("Banks should verify the source of wealth of PEPs.", "Banks need not verify the source of wealth of PEPs."),
    (NO_BANK, "A bank may notify the person involved in the transaction that the transaction has been reported."),
    ("It should be required not to open the account or perform the transaction.",
     "It should open the account and perform the transaction."),
    (TIP_OFF, "If the bank suspects money laundering and CDD would tip off the customer, it shall pursue the CDD process."),
    (OFAC, "Banks may accept unlicensed trade and financial transactions with specified countries, entities, and individuals."),
    (DE_MINIMIS, "Countries must not adopt a de minimis threshold for domestic payments or value transfers."),
]
FAITHFUL = [
    (P, "Banks must not notify the customer."),
    (P, "Banks must file the report within 30 days."),
    ("No bank shall open an anonymous account.", "Banks are prohibited from opening an anonymous account."),
    ("A bank is required to file a SAR.", "A bank must file a SAR."),
    ("A bank may be required to file a CTR.", "A bank must file a CTR."),
    ("The customer shall not be required to furnish an additional OVD.",
     "The customer need not furnish an additional OVD."),
    # Four correct answers that the v0.8 run withheld
    (TIP_OFF, "If the bank suspects money laundering and reasonably believes CDD would tip off the customer, it shall not "
              "pursue CDD and shall instead file an STR with FIU-IND."),
    (OFAC, "Banks must comply with OFAC regulations, including by blocking accounts, and prohibiting or rejecting unlicensed "
           "trade and financial transactions with specified countries, entities, and individuals."),
    (DE_MINIMIS, "Countries may set a de minimis threshold for domestic payments or value transfers, but it cannot exceed "
                 "USD/EUR 1,000."),
    ("Now each layer contributes directly to the output, so propagating gradients through many layers is not mandatory.",
     "Each layer affects the output directly; this reduces the need to propagate gradients through many layers."),
    # Three correct answers the first full v0.5 run withheld, and the FATF wording their fix ran into
    (NO_BANK, "No. A bank may not notify any person involved in the transaction that it was reported, and a SAR is confidential."),
    ("Identification of information required to be obtained (including name, address, taxpayer identification number (TIN), "
     "and date of birth, for individuals), and procedures that address situations in which verification cannot be completed.",
     "It must also obtain an individual's address, TIN, and date of birth, as identifying information for individuals."),
    (OTP, "The bank may use a relative's or known person's mobile number for the customer, but it must clearly record this in "
          "the CAF and must not use the authorised officer's registered mobile number."),
    ("Where it is unable to comply with the CDD requirements, it should be required not to open the account.",
     "If a financial institution cannot comply with the CDD requirements, it should not open the account."),
    ("There shall be no need for a fresh CDD exercise when a customer transfers an account.",
     "Banks are not required to repeat the CDD exercise when a customer transfers an account."),
    ("A bank is prohibited from maintaining an account for a foreign shell bank.119 An exception, however, permits a "
     "bank to maintain an account for a foreign shell bank that is a regulated affiliate.120 31 CFR 1010 also requires "
     "that a bank take reasonable steps.",
     "It is prohibited, except for a foreign shell bank that is a regulated affiliate."),
    ("Dynamic programming must not recompute subproblems.",
     "Dynamic programming can avoid recomputing subproblems."),
    ("Banks may rely on third parties. Banks shall not rely on third parties in high risk countries.",
     "Banks may rely on third parties."),
]


@pytest.mark.parametrize("source,answer", REVERSED)
def test_reversed_duty_is_caught(source, answer):
    assert duty_conflict(answer, [source])


@pytest.mark.parametrize("source,answer", FAITHFUL)
def test_faithful_paraphrase_passes(source, answer):
    assert duty_conflict(answer, [source]) is None


def test_reversed_answer_is_never_verified():
    scored = [ScoredChunk(Chunk("c", REVERSED[0][0], "d.pdf", "D", "§1", 1), 0.9)]
    r = verify_citations(REVERSED[0][1][:-1] + " [1].", scored)
    assert r.status == "partial" and r.contradicted[0]["source"] == "prohibit"
    r = verify_citations(REVERSED[0][1] + " [1]", scored)          # marker after the full stop: how models write it
    assert r.contradicted


def test_pipeline_withholds_reversed_answer(logger, monkeypatch):
    ch = Chunk("c", REVERSED[0][0], "d.pdf", "D", "§1", 1)
    monkeypatch.setattr(pipeline_mod, "generate", fake_gen("Banks must open anonymous accounts [1]."))
    ans = RAGPipeline(FakeRetriever(chunks=(ch,)), logger).answer("Can banks open anonymous accounts?")
    assert ans.refused and ans.refusal_reason == "duty_reversed"
    assert "anonymous" not in str(ans.to_dict()["answer"])
    assert "must open anonymous" in logger.read()[0]["withheld_answer"]      # kept for the reviewer
    monkeypatch.setenv("GUARD_DUTY_ACTION", "flag")
    ans = RAGPipeline(FakeRetriever(chunks=(ch,)), logger).answer("Can banks open anonymous accounts?")
    assert not ans.refused and "duty_reversed" in ans.guardrails
