
import json
import re
from copy import deepcopy

from agents.ollama_client import OllamaClient


class EvidenceCriticAgent:
    """
    Evaluates whether extracted scientific claims are substantively
    supported by their associated quotations and original passages.

    Quotation authenticity and semantic claim support are assessed
    separately.

    LLM assessments are provisional, not ground truth.
    """

    VALID_STATUSES = {
        "supported",
        "partially_supported",
        "unsupported",
        "uncertain"
    }

    def __init__(self, llm=None):
        self.llm = llm or OllamaClient(model="qwen2.5:3b")

    def evaluate(self, evidence_records: list[dict]) -> list[dict]:

        reviewed_records = deepcopy(evidence_records)

        for record in reviewed_records:

            for field in [
                "methods",
                "models_and_architectures",
                "physiological_signals",
                "behavioural_signals",
                "findings",
                "limitations"
            ]:

                for item in record.get(field, []):

                    # Reset assessment fields.
                    item["claim_support_status"] = "not_assessed"
                    item["critic_rationale"] = ""
                    item["critic_review_required"] = True
                    item["synthesis_eligibility"] = "excluded"

                    # An authentic quotation is a prerequisite.
                    if item.get("quotation_verified") is not True:
                        item["claim_support_status"] = "invalid_quote"
                        item["critic_rationale"] = (
                            "The supporting quotation failed "
                            "deterministic quotation verification."
                        )
                        continue

                    try:
                        assessment = self._assess_claim(
                            claim=item.get("claim", ""),
                            quote=item.get("supporting_quote", ""),
                            passage=record.get("passage_text", ""),
                            source=record.get("source", ""),
                            page=record.get("page"),
                            evidence_id=record.get("evidence_id", ""),
                            claim_type=field
                        )

                        status = assessment["status"]

                        item["claim_support_status"] = status
                        item["critic_rationale"] = assessment["rationale"]

                        # Supported claims are provisionally eligible.
                        # A later citation audit and human oversight
                        # remain necessary.
                        if status == "supported":
                            item["synthesis_eligibility"] = "provisional"
                            item["critic_review_required"] = False

                    except Exception as error:

                        item["claim_support_status"] = "uncertain"
                        item["critic_rationale"] = (
                            f"Critic assessment failed: {error}"
                        )
                        item["critic_review_required"] = True

        return reviewed_records

    def _assess_claim(
        self,
        claim: str,
        quote: str,
        passage: str,
        source: str,
        page,
        evidence_id: str,
        claim_type: str
    ) -> dict:

        prompt = f"""
You are an independent scientific evidence critic.

Your task is to determine whether a scientific claim is
substantively supported by its quoted evidence.

EVIDENCE ID: {evidence_id}
SOURCE: {source}
PAGE: {page}
CLAIM TYPE: {claim_type}

EXTRACTED CLAIM:
{claim}

SUPPORTING QUOTATION:
{quote}

ORIGINAL RETRIEVED PASSAGE:
{passage}

Evaluate the relationship between the claim and the evidence.

STRICT ASSESSMENT RULES:

1. Assess only what the quotation and original passage establish.

2. A quotation can be authentic but still fail to support the claim.

3. Do not assume that a broad statement supports specific details.

4. Do not infer the existence of multiple models, datasets,
   algorithms, measurements or experiments unless explicitly
   established by the evidence.

5. Do not infer physiological measurements from facial expressions,
   behavioural observations or multimodal descriptions.

6. Do not convert associations into causal relationships.

7. Do not treat an implication, plausible interpretation or
   general background statement as an explicitly reported result.

8. SUPPORTED:
   The evidence directly and adequately supports the complete claim.

9. PARTIALLY_SUPPORTED:
   Some elements are supported, but other elements are broader,
   more specific or stronger than the evidence permits.

10. UNSUPPORTED:
    The evidence does not substantiate the claim.

11. UNCERTAIN:
    The relationship is ambiguous and cannot be confidently judged.

12. Do not use external knowledge.

13. A claim must not be classified as supported merely because
    it contains terminology also present in the quotation.
    Evaluate whether the evidence establishes the complete
    meaning and specificity of the claim.

Return exactly one JSON object:

{{
    "status": "supported",
    "rationale": "Explain precisely which parts of the claim are supported or unsupported."
}}

Return JSON only.
"""

        response = self.llm.generate_json(prompt)

        assessment = self._parse_assessment(response)

        return assessment

    @classmethod
    def _parse_assessment(cls, response: str) -> dict:

        response = response.strip()

        response = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            response,
            flags=re.IGNORECASE
        )

        start = response.find("{")
        end = response.rfind("}")

        if start == -1 or end == -1:
            raise ValueError("Critic returned no valid JSON object.")

        assessment = json.loads(response[start:end + 1])

        if not isinstance(assessment, dict):
            raise ValueError("Critic response must be a JSON object.")

        status = assessment.get("status")

        if status not in cls.VALID_STATUSES:
            raise ValueError(f"Invalid critic status: {status}")

        rationale = assessment.get("rationale")

        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("Critic rationale is missing.")

        return {
            "status": status,
            "rationale": rationale.strip()
        }
