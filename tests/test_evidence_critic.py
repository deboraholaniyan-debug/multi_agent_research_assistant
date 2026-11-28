
import unittest
from unittest.mock import Mock

from agents.evidence_critic import EvidenceCriticAgent


class TestEvidenceCriticAgent(unittest.TestCase):

    def setUp(self):

        self.llm = Mock()
        self.agent = EvidenceCriticAgent(llm=self.llm)

        self.evidence_records = [
            {
                "evidence_id": "E001",
                "chunk_id": "abc123",
                "source": "research_paper.pdf",
                "page": 5,
                "passage_text": (
                    "The study used supervised training and "
                    "evaluation to estimate cognitive load."
                ),
                "findings": [
                    {
                        "claim": (
                            "The study used supervised training "
                            "to estimate cognitive load."
                        ),
                        "supporting_quote": (
                            "The study used supervised training"
                        ),
                        "quotation_verified": True
                    }
                ],
                "limitations": []
            }
        ]

    def test_supported_claim(self):

        self.llm.generate_json.return_value = (
            '{"status": "supported", '
            '"rationale": "The quotation directly supports the claim."}'
        )

        result = self.agent.evaluate(self.evidence_records)

        finding = result[0]["findings"][0]

        self.assertEqual(
            finding["claim_support_status"],
            "supported"
        )

        self.assertEqual(
            finding["synthesis_eligibility"],
            "provisional"
        )

        self.assertFalse(finding["critic_review_required"])

    def test_partially_supported_claim(self):

        self.llm.generate_json.return_value = (
            '{"status": "partially_supported", '
            '"rationale": "Only part of the claim is established."}'
        )

        result = self.agent.evaluate(self.evidence_records)

        finding = result[0]["findings"][0]

        self.assertEqual(
            finding["claim_support_status"],
            "partially_supported"
        )

        self.assertEqual(
            finding["synthesis_eligibility"],
            "excluded"
        )

        self.assertTrue(finding["critic_review_required"])

    def test_unsupported_claim(self):

        self.llm.generate_json.return_value = (
            '{"status": "unsupported", '
            '"rationale": "The quotation does not establish the claim."}'
        )

        result = self.agent.evaluate(self.evidence_records)

        finding = result[0]["findings"][0]

        self.assertEqual(
            finding["claim_support_status"],
            "unsupported"
        )

        self.assertEqual(
            finding["synthesis_eligibility"],
            "excluded"
        )

    def test_uncertain_claim(self):

        self.llm.generate_json.return_value = (
            '{"status": "uncertain", '
            '"rationale": "The evidence is ambiguous."}'
        )

        result = self.agent.evaluate(self.evidence_records)

        finding = result[0]["findings"][0]

        self.assertEqual(
            finding["claim_support_status"],
            "uncertain"
        )

        self.assertTrue(finding["critic_review_required"])

        self.assertEqual(
            finding["synthesis_eligibility"],
            "excluded"
        )

    def test_invalid_quotation_skips_critic(self):

        records = [
            {
                **self.evidence_records[0],
                "findings": [
                    {
                        "claim": "An unsupported claim.",
                        "supporting_quote": "A quotation not in the passage.",
                        "quotation_verified": False
                    }
                ]
            }
        ]

        result = self.agent.evaluate(records)

        finding = result[0]["findings"][0]

        self.assertEqual(
            finding["claim_support_status"],
            "invalid_quote"
        )

        self.assertEqual(
            finding["synthesis_eligibility"],
            "excluded"
        )

        self.llm.generate_json.assert_not_called()

    def test_critic_failure_requires_review(self):

        self.llm.generate_json.side_effect = RuntimeError(
            "Ollama connection failed"
        )

        result = self.agent.evaluate(self.evidence_records)

        finding = result[0]["findings"][0]

        self.assertEqual(
            finding["claim_support_status"],
            "uncertain"
        )

        self.assertTrue(finding["critic_review_required"])

        self.assertEqual(
            finding["synthesis_eligibility"],
            "excluded"
        )

    def test_original_records_are_not_modified(self):

        original_status = self.evidence_records[0]["findings"][0].copy()

        self.llm.generate_json.return_value = (
            '{"status": "supported", '
            '"rationale": "Direct support."}'
        )

        self.agent.evaluate(self.evidence_records)

        self.assertEqual(
            self.evidence_records[0]["findings"][0],
            original_status
        )

    def test_invalid_critic_response_is_rejected(self):

        with self.assertRaises(ValueError):

            self.agent._parse_assessment(
                '{"status": "highly_supported", '
                '"rationale": "Invalid status."}'
            )


if __name__ == "__main__":
    unittest.main()
