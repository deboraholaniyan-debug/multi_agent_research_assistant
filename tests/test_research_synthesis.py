
import unittest

from agents.research_synthesis import ResearchSynthesisAgent


class MockLLM:
    def __init__(self, response):
        self.response = response
        self.calls = 0

    def generate(self, prompt):
        self.calls += 1
        return self.response


def make_claim(
    field="findings",
    evidence_id="E001",
    claim="The model improved prediction accuracy.",
    quote="The model improved prediction accuracy by 12%.",
    source="study.pdf",
    page=5,
    verified=True,
    status="supported",
    eligibility="provisional"
):
    return {
        "claim": claim,
        "supporting_quote": quote,
        "quotation_verified": verified,
        "claim_support_status": status,
        "synthesis_eligibility": eligibility
    }


def make_record(evidence_id="E001", source="study.pdf", page=5):
    record = {
        "evidence_id": evidence_id,
        "source": source,
        "page": page,
        "methods": [],
        "models_and_architectures": [],
        "physiological_signals": [],
        "behavioural_signals": [],
        "findings": [],
        "limitations": []
    }

    record["findings"].append(make_claim())
    return record


class TestResearchSynthesisAgent(unittest.TestCase):

    def setUp(self):
        self.llm = MockLLM(
            "The model improved prediction accuracy [E001, study.pdf, p. 5]."
        )
        self.agent = ResearchSynthesisAgent(self.llm)

    def test_all_six_claim_categories_are_defined(self):
        expected = {
            "methods",
            "models_and_architectures",
            "physiological_signals",
            "behavioural_signals",
            "findings",
            "limitations"
        }

        self.assertEqual(set(self.agent.CLAIM_FIELDS), expected)

    def test_verified_supported_claim_is_approved(self):
        claim = make_claim()
        self.assertTrue(self.agent._is_approved(claim))

    def test_unverified_claim_is_excluded(self):
        claim = make_claim(verified=False)
        self.assertFalse(self.agent._is_approved(claim))

    def test_unsupported_claim_is_excluded(self):
        claim = make_claim(status="unsupported")
        self.assertFalse(self.agent._is_approved(claim))

    def test_partially_supported_claim_is_excluded(self):
        claim = make_claim(status="partially_supported")
        self.assertFalse(self.agent._is_approved(claim))

    def test_uncertain_claim_is_excluded(self):
        claim = make_claim(status="uncertain")
        self.assertFalse(self.agent._is_approved(claim))

    def test_non_provisional_claim_is_excluded(self):
        claim = make_claim(eligibility="excluded")
        self.assertFalse(self.agent._is_approved(claim))

    def test_empty_claim_is_excluded(self):
        claim = make_claim(claim=" ")
        self.assertFalse(self.agent._is_approved(claim))

    def test_empty_supporting_quote_is_excluded(self):
        claim = make_claim(quote="")
        self.assertFalse(self.agent._is_approved(claim))

    def test_all_six_categories_are_retained(self):
        record = make_record()

        for field in self.agent.CLAIM_FIELDS:
            if field != "findings":
                record[field] = [
                    make_claim(field=field, claim=f"Claim for {field}")
                ]

        approved = self.agent._approved_records([record])

        self.assertEqual(len(approved), 1)

        for field in self.agent.CLAIM_FIELDS:
            self.assertEqual(len(approved[0][field]), 1)

    def test_missing_source_metadata_excludes_record(self):
        record = make_record()
        record["source"] = ""

        approved = self.agent._approved_records([record])

        self.assertEqual(approved, [])

    def test_missing_page_metadata_excludes_record(self):
        record = make_record()
        record["page"] = None

        approved = self.agent._approved_records([record])

        self.assertEqual(approved, [])

    def test_valid_citation_passes(self):
        registry = {
            "E001": {
                "source": "study.pdf",
                "page": "5"
            }
        }

        text = "The model improved prediction [E001, study.pdf, p. 5]."

        valid, errors = self.agent._validate_citations(text, registry)

        self.assertTrue(valid)
        self.assertEqual(errors, [])

    def test_unknown_evidence_id_fails(self):
        registry = {
            "E001": {
                "source": "study.pdf",
                "page": "5"
            }
        }

        text = "The result was positive [E002, study.pdf, p. 5]."

        valid, errors = self.agent._validate_citations(text, registry)

        self.assertFalse(valid)
        self.assertTrue(errors)

    def test_wrong_filename_fails(self):
        registry = {
            "E001": {
                "source": "study.pdf",
                "page": "5"
            }
        }

        text = "The result was positive [E001, other.pdf, p. 5]."

        valid, errors = self.agent._validate_citations(text, registry)

        self.assertFalse(valid)
        self.assertTrue(errors)

    def test_wrong_page_fails(self):
        registry = {
            "E001": {
                "source": "study.pdf",
                "page": "5"
            }
        }

        text = "The result was positive [E001, study.pdf, p. 8]."

        valid, errors = self.agent._validate_citations(text, registry)

        self.assertFalse(valid)
        self.assertTrue(errors)

    def test_missing_citation_fails(self):
        registry = {
            "E001": {
                "source": "study.pdf",
                "page": "5"
            }
        }

        valid, errors = self.agent._validate_citations(
            "The model improved prediction accuracy.",
            registry
        )

        self.assertFalse(valid)
        self.assertTrue(errors)

    def test_malformed_citation_fails(self):
        registry = {
            "E001": {
                "source": "study.pdf",
                "page": "5"
            }
        }

        text = "The result was positive [E001, study.pdf, page five]."

        valid, errors = self.agent._validate_citations(text, registry)

        self.assertFalse(valid)
        self.assertTrue(errors)

    def test_conflicting_registry_metadata_is_rejected(self):
        records = [
            make_record("E001", "study.pdf", 5),
            make_record("E001", "different.pdf", 8)
        ]

        with self.assertRaises(ValueError):
            self.agent._build_citation_registry(records)

    def test_non_dictionary_records_are_ignored(self):
        approved = self.agent._approved_records(
            [None, "invalid", make_record()]
        )

        self.assertEqual(len(approved), 1)

    def test_original_records_are_not_modified(self):
        record = make_record()
        original = {
            key: value.copy() if isinstance(value, list) else value
            for key, value in record.items()
        }

        self.agent._approved_records([record])

        self.assertEqual(record, original)


if __name__ == "__main__":
    unittest.main()
