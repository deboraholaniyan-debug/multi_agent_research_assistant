
import json
import re

from agents.ollama_client import OllamaClient


class EvidenceAnalysisAgent:
    """
    Extracts structured, traceable scientific evidence from
    retrieved PDF passages.

    Research claims are represented as claim-quotation pairs.
    Retrieval metadata remains authoritative and is never
    generated or overwritten by the language model.

    Each passage receives a maximum of two extraction attempts.

    Invalid JSON, invalid schemas and unverifiable quotations
    trigger one retry.

    Failed extraction never produces an approved claim.
    """

    CLAIM_FIELDS = [
        "methods",
        "models_and_architectures",
        "physiological_signals",
        "behavioural_signals",
        "findings",
        "limitations",
    ]

    LIST_FIELDS = [
        "study_discussed",
        *CLAIM_FIELDS,
        "insufficient_information",
    ]

    ALLOWED_CITATION_TYPES = {
        "primary_evidence",
        "secondary_citation",
        "mixed",
        "unclassified",
    }

    MAX_ATTEMPTS = 2

    def __init__(self, llm=None):
        self.llm = llm or OllamaClient(model="qwen2.5:3b")

    # ========================================================
    # 1. MAIN EXTRACTION METHOD
    # ========================================================

    def analyse(self, passages: list[dict]) -> list[dict]:
        """
        Extract evidence from retrieved passages.

        Retrieval metadata is preserved independently of the LLM.

        Every extracted quotation is checked against the original
        retrieved passage before the record is returned.
        """

        if not passages:
            return []

        evidence_records = []

        for number, passage in enumerate(passages, start=1):

            evidence_id = f"E{number:03d}"

            # ------------------------------------------------
            # Validate and preserve retrieval metadata.
            # ------------------------------------------------

            if not isinstance(passage, dict):
                evidence_records.append(
                    self._failed_record(
                        evidence_id=evidence_id,
                        chunk_id=None,
                        source="Unknown source",
                        page=None,
                        retrieval_score=0.0,
                        passage_text="",
                        error="Retrieved passage is not a valid dictionary.",
                    )
                )
                continue

            source = passage.get("source", "Unknown source")
            chunk_id = passage.get("chunk_id")
            passage_text = passage.get("text", "")

            try:
                page = int(passage.get("page"))
            except (TypeError, ValueError):
                page = None

            try:
                retrieval_score = float(
                    passage.get("score", 0.0)
                )
            except (TypeError, ValueError):
                retrieval_score = 0.0

            if not isinstance(passage_text, str) or not passage_text.strip():

                evidence_records.append(
                    self._failed_record(
                        evidence_id=evidence_id,
                        chunk_id=chunk_id,
                        source=source,
                        page=page,
                        retrieval_score=retrieval_score,
                        passage_text="",
                        error="Retrieved passage contains no valid text.",
                    )
                )
                continue

            if page is None:

                evidence_records.append(
                    self._failed_record(
                        evidence_id=evidence_id,
                        chunk_id=chunk_id,
                        source=source,
                        page=None,
                        retrieval_score=retrieval_score,
                        passage_text=passage_text,
                        error="Retrieved passage has an invalid or missing page number.",
                    )
                )
                continue

            # ------------------------------------------------
            # Construct the extraction prompt.
            # ------------------------------------------------

            prompt = self._build_extraction_prompt(
                evidence_id=evidence_id,
                source=source,
                page=page,
                passage_text=passage_text,
            )

            record = None

            # ------------------------------------------------
            # Attempt extraction and validation.
            # ------------------------------------------------

            for attempt in range(self.MAX_ATTEMPTS):

                try:

                    raw_response = self.llm.generate_json(prompt)

                    record = self._parse_json(raw_response)

                    # Retrieval metadata is authoritative.
                    # The LLM cannot replace these values.

                    record["evidence_id"] = evidence_id
                    record["chunk_id"] = chunk_id
                    record["source"] = source
                    record["page"] = page
                    record["retrieval_score"] = retrieval_score

                    # Preserve the exact retrieved passage.
                    record["passage_text"] = passage_text

                    # Deterministically verify all quotations.
                    record = self._validate_quotes(record)

                    invalid_quotes = [
                        item
                        for field in self.CLAIM_FIELDS
                        for item in record[field]
                        if item.get("quotation_verified") is not True
                    ]

                    # Retry if one or more quotations fail.
                    if invalid_quotes:

                        if attempt < self.MAX_ATTEMPTS - 1:
                            prompt += self._quotation_retry_instruction()
                            continue

                    # A final attempt may retain unverified claims.
                    # They remain explicitly marked as unverified.
                    break

                except Exception as error:

                    if attempt < self.MAX_ATTEMPTS - 1:

                        prompt += self._json_retry_instruction()
                        continue

                    record = self._failed_record(
                        evidence_id=evidence_id,
                        chunk_id=chunk_id,
                        source=source,
                        page=page,
                        retrieval_score=retrieval_score,
                        passage_text=passage_text,
                        error=error,
                    )

            # ------------------------------------------------
            # Protect against an empty extraction result.
            # ------------------------------------------------

            if record is None:

                record = self._failed_record(
                    evidence_id=evidence_id,
                    chunk_id=chunk_id,
                    source=source,
                    page=page,
                    retrieval_score=retrieval_score,
                    passage_text=passage_text,
                    error="Extraction did not produce a valid record.",
                )

            evidence_records.append(record)

        return evidence_records

    # ========================================================
    # 2. EXTRACTION PROMPT
    # ========================================================

    @staticmethod
    def _build_extraction_prompt(
        evidence_id,
        source,
        page,
        passage_text,
    ):

        return f"""
You are a scientific evidence extraction assistant.

Extract explicitly reported scientific information from the
retrieved passage.

EVIDENCE ID: {evidence_id}
SOURCE: {source}
PDF PAGE: {page}

ORIGINAL PASSAGE:
{passage_text}

RETURN EXACTLY ONE VALID JSON OBJECT.

Use this schema:

{{
    "study_discussed": [],
    "citation_type": "primary_evidence",
    "methods": [],
    "models_and_architectures": [],
    "physiological_signals": [],
    "behavioural_signals": [],
    "findings": [],
    "limitations": [],
    "insufficient_information": []
}}

Each item in a claim category must follow this structure:

{{
    "claim": "A concise description of an explicitly supported claim",
    "supporting_quote": "An exact quotation copied from the passage"
}}

EXTRACTION RULES:

1. Extract only information explicitly supported by the passage.

2. Every claim in the six claim categories must contain:
   - claim
   - supporting_quote

3. EXACT SOURCE QUOTATION REQUIREMENT:

   Every supporting_quote must be an exact, contiguous quotation
   copied directly from ORIGINAL PASSAGE.

   Preserve the original spelling, punctuation, capitalisation,
   OCR errors, hyphenation and unusual word breaks.

   NEVER:
   - Correct spelling or OCR errors.
   - Replace misspelled words with conventional spelling.
   - Reconstruct words split across lines.
   - Improve grammar or punctuation.
   - Paraphrase or summarise a quotation.
   - Combine separate sentences into a reconstructed quotation.

   For example, if the original passage says "fnal dataset",
   the supporting_quote must also say "fnal dataset", not
   "final dataset".

   The claim itself may be expressed concisely in your own words,
   but the supporting_quote must remain verbatim.

   If you cannot reproduce an exact quotation, omit that claim.

4. Extract methods separately from models and architectures.

   A method is a research or computational procedure.
   A model or architecture is a named or explicitly described
   computational model.

5. Extract physiological signals only when the passage explicitly
   identifies a physiological measurement or signal.

6. Extract behavioural signals only when the passage explicitly
   identifies an observable behaviour, interaction or activity.

7. Do not classify facial expressions, eye-related measures,
   physiological measurements or interaction events without
   sufficient evidence from the passage.

8. Do not infer physiological or behavioural signals merely
   because a dataset is described as multimodal.

9. Do not infer that a model was trained, tested or evaluated
   unless the passage explicitly establishes this.

10. Do not turn associations into causal relationships.

11. Do not invent authors, publication years, algorithms,
    architectures, datasets, metrics or experimental results.

12. Do not confuse a cited study with the current paper's own
    methods or findings.

13. PRIMARY EVIDENCE:
    Use primary_evidence when the passage reports the current
    paper's own methods, dataset, experiments or findings.

14. SECONDARY CITATION:
    Use secondary_citation when the passage discusses or attributes
    information to another research study.

15. MIXED EVIDENCE:
    Use mixed when the passage contains both original research
    and discussion of other studies.

16. A bibliography entry alone does not establish a study's
    methods, findings or limitations.

17. Do not classify a passage as primary evidence merely because
    it comes from a methodology or introduction section.

18. If a category is not explicitly supported, return an empty list.

19. Use insufficient_information to identify relevant information
    that the passage does not establish. Do not treat missing
    information as proof that a method or signal was not used.

20. Before returning JSON, verify that every supporting_quote
    is copied exactly from ORIGINAL PASSAGE.

21. citation_type MUST be one string, not a list or object:
    - primary_evidence
    - secondary_citation
    - mixed
    - unclassified

22. Every list field must be a JSON array.
    Do not return null, strings or objects in place of arrays.

23. Return JSON only. Do not use Markdown fences or explanations.
"""

    # ========================================================
    # 3. RETRY INSTRUCTIONS
    # ========================================================

    @staticmethod
    def _quotation_retry_instruction():

        return """

RETRY: QUOTATION VERIFICATION FAILED.

Some quotations in your previous response did not match
the original passage.

Try again using the ORIGINAL PASSAGE.

Copy each supporting_quote exactly, character for character.

Preserve:
- OCR errors
- Original spelling
- Punctuation
- Capitalisation
- Hyphenation
- Unusual word breaks

Do not correct, reconstruct or improve source text.

If an exact quotation cannot be copied, omit that claim.

Return one valid JSON object using the original schema.
"""

    @staticmethod
    def _json_retry_instruction():

        return """

RETRY: INVALID JSON RESPONSE.

Your previous response was empty, malformed or did not
conform to the required JSON schema.

Return one complete, syntactically valid JSON object.

IMPORTANT:

1. Use double quotes for all JSON keys and string values.
2. Do not include trailing commas.
3. Do not include comments.
4. Do not use Markdown code fences.
5. Every required field must be present.
6. Every list field must contain a JSON array.
7. citation_type must be one string, not a list.
8. Every claim must contain claim and supporting_quote.
9. Preserve original passage wording in quotations.

Return JSON only.
"""

    # ========================================================
    # 4. JSON PARSING AND SCHEMA VALIDATION
    # ========================================================

    @classmethod
    def _parse_json(cls, response: str) -> dict:
        """
        Parse and validate the LLM's structured response.

        Handles optional Markdown fences and surrounding text.
        Invalid responses raise an exception and trigger retry.

        Invalid citation classifications are safely downgraded
        to unclassified rather than causing extraction failure.
        """

        if not isinstance(response, str) or not response.strip():

            raise ValueError(
                "The extraction model returned an empty response."
            )

        response = response.strip()

        # Remove optional Markdown code fences.
        response = re.sub(
            r"^\s*```(?:json)?\s*",
            "",
            response,
            flags=re.IGNORECASE,
        )

        response = re.sub(
            r"\s*```\s*$",
            "",
            response,
        ).strip()

        # ----------------------------------------------------
        # Locate and parse the first valid JSON object.
        # JSONDecoder.raw_decode handles trailing explanations
        # without relying on the last closing brace.
        # ----------------------------------------------------

        decoder = json.JSONDecoder()
        record = None
        last_error = None

        for match in re.finditer(r"\{", response):

            try:
                candidate, _ = decoder.raw_decode(
                    response[match.start():]
                )

                if isinstance(candidate, dict):
                    record = candidate
                    break

            except json.JSONDecodeError as error:
                last_error = error

        if record is None:

            if last_error is not None:
                raise ValueError(
                    f"Invalid JSON response: {last_error}"
                ) from last_error

            raise ValueError(
                "No valid JSON object was returned."
            )

        if not isinstance(record, dict):

            raise ValueError(
                "Expected a JSON object."
            )

        # ----------------------------------------------------
        # Validate required fields.
        # ----------------------------------------------------

        required_fields = [
            "study_discussed",
            "citation_type",
            *cls.CLAIM_FIELDS,
            "insufficient_information",
        ]

        for field in required_fields:

            if field not in record:

                raise ValueError(
                    f"Missing JSON field: {field}"
                )

        # ----------------------------------------------------
        # FIX: Validate citation_type without assuming that
        # the LLM returned a hashable string.
        #
        # A list, dictionary, number, null or unknown string
        # is safely converted to unclassified.
        # ----------------------------------------------------

        citation_type = record.get("citation_type")

        if (
            not isinstance(citation_type, str)
            or citation_type not in cls.ALLOWED_CITATION_TYPES
        ):
            record["citation_type"] = "unclassified"

        # ----------------------------------------------------
        # Validate all list fields.
        # ----------------------------------------------------

        for field in cls.LIST_FIELDS:

            if not isinstance(record[field], list):

                raise ValueError(
                    f"Expected a list for field: {field}"
                )

        # ----------------------------------------------------
        # Validate every claim-quotation pair.
        # ----------------------------------------------------

        for field in cls.CLAIM_FIELDS:

            validated_items = []

            for item in record[field]:

                if not isinstance(item, dict):

                    raise ValueError(
                        f"Invalid claim structure in {field}. "
                        "Expected an object containing claim "
                        "and supporting_quote."
                    )

                claim = item.get("claim")
                quote = item.get("supporting_quote")

                if not isinstance(claim, str) or not claim.strip():

                    raise ValueError(
                        f"Missing or invalid claim in {field}."
                    )

                if not isinstance(quote, str) or not quote.strip():

                    raise ValueError(
                        f"Missing or invalid supporting quotation "
                        f"in {field}."
                    )

                validated_items.append({
                    "claim": claim.strip(),
                    "supporting_quote": quote.strip(),
                })

            record[field] = validated_items

        return record

    # ========================================================
    # 5. DETERMINISTIC QUOTATION VERIFICATION
    # ========================================================

    @classmethod
    def _validate_quotes(cls, record: dict) -> dict:
        """
        Verify that every supporting quotation occurs in the
        original retrieved passage.

        Whitespace normalisation accommodates PDF line wrapping.

        This verifies quotation presence, not semantic entailment.
        Semantic support is evaluated separately by the critic.
        """

        original_text = record.get("passage_text", "")

        if not isinstance(original_text, str):
            original_text = ""

        normalised_original = re.sub(
            r"\s+",
            " ",
            original_text,
        ).strip()

        for field in cls.CLAIM_FIELDS:

            for item in record.get(field, []):

                quote = item.get("supporting_quote", "")

                if not isinstance(quote, str):
                    quote = ""

                normalised_quote = re.sub(
                    r"\s+",
                    " ",
                    quote,
                ).strip()

                verified = (
                    bool(normalised_quote)
                    and normalised_quote in normalised_original
                )

                item["quotation_verified"] = verified

                if verified:

                    item["verification_note"] = (
                        "Supporting quotation matched the retrieved "
                        "passage after whitespace normalisation."
                    )

                else:

                    item["verification_note"] = (
                        "The supporting quotation could not be matched "
                        "to the retrieved passage. The claim must not "
                        "be treated as verified evidence."
                    )

        return record

    # ========================================================
    # 6. SAFE FAILURE RECORD
    # ========================================================

    @classmethod
    def _failed_record(
        cls,
        evidence_id,
        chunk_id,
        source,
        page,
        retrieval_score,
        passage_text,
        error,
    ):
        """
        Retain provenance and original passage when extraction fails.

        No extracted claim is admitted from a failed record.
        """

        record = {
            "evidence_id": evidence_id,
            "chunk_id": chunk_id,
            "source": source,
            "page": page,
            "retrieval_score": retrieval_score,
            "passage_text": passage_text,
            "study_discussed": [],
            "citation_type": "unclassified",
            "insufficient_information": [
                f"Evidence extraction or validation failed: {error}"
            ],
        }

        for field in cls.CLAIM_FIELDS:
            record[field] = []

        return record
