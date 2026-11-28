
import unittest
from unittest.mock import Mock

from agents.evidence_analysis import EvidenceAnalysisAgent


class TestEvidenceAnalysisAgent(unittest.TestCase):

    def setUp(self):
        self.agent = EvidenceAnalysisAgent(llm=Mock())

    def test_all_six_claim_categories_are_supported(self):

        response = {
            "study_discussed": [],
            "citation_type": "primary_evidence",
            "methods": [],
            "models_and_architectures": [],
            "physiological_signals": [],
            "behavioural_signals": [],
            "findings": [],
            "limitations": [],
            "insufficient_information": []
        }

        for field in self.agent.CLAIM_FIELDS:
            response[field] = [{
                "claim": f"Example claim for {field}",
                "supporting_quote": "The model achieved 90% accuracy"
            }]

        parsed = self.agent._parse_json(
            __import__("json").dumps(response)
        )

        for field in self.agent.CLAIM_FIELDS:
            self.assertEqual(len(parsed[field]), 1)

    def test_exact_quotation_is_verified(self):

        record = {
            "passage_text": (
                "The model achieved 90% accuracy "
                "on the evaluation dataset."
            ),
            "findings": [{
                "claim": "The model achieved 90% accuracy.",
                "supporting_quote": "The model achieved 90% accuracy"
            }],
            "methods": [],
            "models_and_architectures": [],
            "physiological_signals": [],
            "behavioural_signals": [],
            "limitations": []
        }

        result = self.agent._validate_quotes(record)

        self.assertTrue(
            result["findings"][0]["quotation_verified"]
        )

    def test_whitespace_normalisation_is_supported(self):

        record = {
            "passage_text": (
                "The model achieved 90%\naccuracy."
            ),
            "findings": [{
                "claim": "The model achieved 90% accuracy.",
                "supporting_quote": "The model achieved 90% accuracy"
            }],
            "methods": [],
            "models_and_architectures": [],
            "physiological_signals": [],
            "behavioural_signals": [],
            "limitations": []
        }

        result = self.agent._validate_quotes(record)

        self.assertTrue(
            result["findings"][0]["quotation_verified"]
        )

    def test_invented_quotation_is_rejected(self):

        record = {
            "passage_text": "The study used a CNN model.",
            "findings": [{
                "claim": "The model achieved 99% accuracy.",
                "supporting_quote": "The model achieved 99% accuracy."
            }],
            "methods": [],
            "models_and_architectures": [],
            "physiological_signals": [],
            "behavioural_signals": [],
            "limitations": []
        }

        result = self.agent._validate_quotes(record)

        self.assertFalse(
            result["findings"][0]["quotation_verified"]
        )

    def test_missing_claim_quotation_is_rejected(self):

        response = {
            "study_discussed": [],
            "citation_type": "primary_evidence",
            "methods": [],
            "models_and_architectures": [],
            "physiological_signals": [],
            "behavioural_signals": [],
            "findings": [{
                "claim": "A reported finding"
            }],
            "limitations": [],
            "insufficient_information": []
        }

        with self.assertRaises(ValueError):
            self.agent._parse_json(
                __import__("json").dumps(response)
            )

    def test_invalid_citation_type_becomes_unclassified(self):

        response = {
            "study_discussed": [],
            "citation_type": "invented_classification",
            "methods": [],
            "models_and_architectures": [],
            "physiological_signals": [],
            "behavioural_signals": [],
            "findings": [],
            "limitations": [],
            "insufficient_information": []
        }

        parsed = self.agent._parse_json(
            __import__("json").dumps(response)
        )

        self.assertEqual(
            parsed["citation_type"],
            "unclassified"
        )


if __name__ == "__main__":
    unittest.main()
