
import json
import streamlit as st

from config import INDEX_DIR, TOP_K
from retrieval.indexing import ResearchVectorStore

from agents.ollama_client import OllamaClient
from agents.evidence_analysis import EvidenceAnalysisAgent
from agents.evidence_critic import EvidenceCriticAgent
from agents.research_synthesis import ResearchSynthesisAgent


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Multi-Agent Scientific Research Assistant",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Multi-Agent Scientific Research Assistant")

st.write(
    "An evidence-governed research assistant that retrieves "
    "scientific literature, extracts traceable evidence, evaluates "
    "claim-level support and generates research-grounded syntheses."
)


# ============================================================
# 2. INITIALISE COMPONENTS
# ============================================================

@st.cache_resource
def load_components():

    vector_store = ResearchVectorStore(INDEX_DIR)
    vector_store.load_index()

    llm = OllamaClient(model="qwen2.5:3b")

    evidence_agent = EvidenceAnalysisAgent(llm)
    critic_agent = EvidenceCriticAgent(llm)
    synthesis_agent = ResearchSynthesisAgent(llm)

    return (
        vector_store,
        llm,
        evidence_agent,
        critic_agent,
        synthesis_agent
    )


try:

    (
        vector_store,
        llm,
        evidence_agent,
        critic_agent,
        synthesis_agent
    ) = load_components()

    st.success(
        f"Research library loaded: {len(vector_store.chunks)} passages"
    )

except Exception as error:

    st.error(f"Initialisation failed: {error}")
    st.stop()


# ============================================================
# 3. RESEARCH QUESTION
# ============================================================

st.subheader("Ask a research question")

question = st.text_area(
    "Enter your research question",
    placeholder=(
        "What computational methods, machine learning models and "
        "physiological or behavioural signals are used to estimate "
        "cognitive load in online learning environments?"
    ),
    height=120
)

top_k = st.slider(
    "Number of evidence passages",
    min_value=3,
    max_value=10,
    value=min(TOP_K, 5)
)


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================


def prepare_verified_evidence(evidence_records):
    """
    Prepare evidence for synthesis.

    A claim is admitted only when:
    1. Its supporting quotation is verified.
    2. The Evidence Critic classifies it as supported.
    3. Its synthesis eligibility is provisional.

    All six evidence categories are preserved.
    Primary, secondary and mixed evidence remain separate.
    """

    claim_fields = [
        "methods",
        "models_and_architectures",
        "physiological_signals",
        "behavioural_signals",
        "findings",
        "limitations"
    ]

    synthesis_records = []

    for record in evidence_records:

        verified_claims = {}

        for field in claim_fields:

            verified_claims[field] = [
                item
                for item in record.get(field, [])
                if (
                    isinstance(item, dict)
                    and item.get("quotation_verified") is True
                    and item.get("claim_support_status") == "supported"
                    and item.get("synthesis_eligibility") == "provisional"
                )
            ]

        # Exclude records with no eligible claims in any category.
        if not any(verified_claims.values()):
            continue

        # Preserve source provenance and all six approved categories.
        synthesis_record = {
            "evidence_id": record["evidence_id"],
            "chunk_id": record.get("chunk_id"),
            "source": record["source"],
            "page": record["page"],
            "citation_type": record.get(
                "citation_type",
                "unclassified"
            )
        }

        synthesis_record.update(verified_claims)

        synthesis_records.append(synthesis_record)

    primary_evidence = [
        record for record in synthesis_records
        if record["citation_type"] == "primary_evidence"
    ]

    secondary_evidence = [
        record for record in synthesis_records
        if record["citation_type"] == "secondary_citation"
    ]

    mixed_evidence = [
        record for record in synthesis_records
        if record["citation_type"] == "mixed"
    ]

    return (
        primary_evidence,
        secondary_evidence,
        mixed_evidence,
        synthesis_records
    )




def count_approved_claims(records):
    """
    Count approved claims across all six evidence categories.
    """

    claim_fields = [
        "methods",
        "models_and_architectures",
        "physiological_signals",
        "behavioural_signals",
        "findings",
        "limitations"
    ]

    return sum(
        len(record.get(field, []))
        for record in records
        for field in claim_fields
    )



def count_claim_status(evidence_records, status):
    """
    Count extracted claims assigned a particular critic status.
    """

    total = 0

    for record in evidence_records:

        for field in ["findings", "limitations"]:

            for item in record.get(field, []):

                if item.get("claim_support_status") == status:
                    total += 1

    return total


def build_evidence_report(
    research_question,
    answer,
    evidence,
    evidence_records,
    primary_evidence,
    secondary_evidence,
    mixed_evidence,
    synthesis_records
):
    """
    Generate a downloadable Markdown research report.
    """

    approved_claims = count_approved_claims(synthesis_records)

    return f"""# Multi-Agent Scientific Research Report

## Research Question

{research_question}

## Research Synthesis

{answer}

---

## Evidence Verification Summary

| Measurement | Count |
|---|---:|
| Retrieved passages | {len(evidence)} |
| Approved primary records | {len(primary_evidence)} |
| Approved secondary records | {len(secondary_evidence)} |
| Approved mixed records | {len(mixed_evidence)} |
| Total approved records | {len(synthesis_records)} |
| Total approved claims | {approved_claims} |
| Supported claims | {count_claim_status(evidence_records, "supported")} |
| Partially supported claims | {count_claim_status(evidence_records, "partially_supported")} |
| Unsupported claims | {count_claim_status(evidence_records, "unsupported")} |
| Uncertain claims | {count_claim_status(evidence_records, "uncertain")} |

## Approved Primary Evidence

{json.dumps(primary_evidence, ensure_ascii=False, indent=2)}

## Approved Secondary Evidence

{json.dumps(secondary_evidence, ensure_ascii=False, indent=2)}

## Approved Mixed Evidence

{json.dumps(mixed_evidence, ensure_ascii=False, indent=2)}

## Complete Evidence Ledger

{json.dumps(evidence_records, ensure_ascii=False, indent=2)}

---

## Retrieved Research Passages

{json.dumps(evidence, ensure_ascii=False, indent=2)}

---

## Methodological Note

The synthesis uses claims that passed deterministic quotation
verification and received a supported assessment from the
Evidence Critic Agent.

Critic assessments are model-generated judgements and should
not be interpreted as independent human verification.

Primary, secondary and mixed evidence are distinguished
according to the evidence classification produced during
evidence analysis.

The absence of information in retrieved passages does not
establish that the information is absent from the original
research publications.
"""


# ============================================================
# 5. RESEARCH WORKFLOW
# ============================================================

if st.button(
    "Generate Research Synthesis",
    type="primary"
):

    if not question.strip():

        st.warning("Please enter a research question.")
        st.stop()

    # --------------------------------------------------------
    # STAGE 1: LITERATURE RETRIEVAL
    # --------------------------------------------------------

    st.divider()
    st.subheader("Stage 1: Literature Retrieval")

    with st.spinner(
        "Retrieving relevant scientific research passages..."
    ):

        try:

            evidence = vector_store.search(
                question,
                top_k=top_k
            )

        except Exception as error:

            st.error(f"Retrieval failed: {error}")
            st.stop()

    if not evidence:

        st.warning(
            "No relevant evidence was retrieved from the research library."
        )
        st.stop()

    st.success(
        f"Retrieved {len(evidence)} relevant research passages."
    )

    # --------------------------------------------------------
    # STAGE 2: EVIDENCE ANALYSIS
    # --------------------------------------------------------

    st.divider()
    st.subheader("Stage 2: Structured Evidence Extraction")

    with st.spinner(
        "Evidence Analysis Agent is extracting scientific evidence..."
    ):

        try:

            evidence_records = evidence_agent.analyse(
                evidence
            )

        except Exception as error:

            st.error(
                f"Evidence analysis failed: {error}"
            )
            st.stop()

    if not evidence_records:

        st.warning(
            "The Evidence Analysis Agent did not generate any records."
        )
        st.stop()

    st.success(
        f"Generated {len(evidence_records)} structured evidence records."
    )

    # --------------------------------------------------------
    # STAGE 3: EVIDENCE CRITIC
    # --------------------------------------------------------

    st.divider()
    st.subheader("Stage 3: Claim-Level Evidence Assessment")

    with st.spinner(
        "Evidence Critic Agent is evaluating extracted claims..."
    ):

        try:

            evidence_records = critic_agent.evaluate(
                evidence_records
            )

        except Exception as error:

            st.error(
                f"Evidence criticism failed: {error}"
            )
            st.stop()

    # --------------------------------------------------------
    # STAGE 4: EVIDENCE APPROVAL AND CLASSIFICATION
    # --------------------------------------------------------

    st.divider()
    st.subheader("Stage 4: Evidence Approval")

    (
        primary_evidence,
        secondary_evidence,
        mixed_evidence,
        synthesis_records
    ) = prepare_verified_evidence(
        evidence_records
    )

    approved_claims = count_approved_claims(
        synthesis_records
    )

    supported_claims = count_claim_status(
        evidence_records,
        "supported"
    )

    partially_supported_claims = count_claim_status(
        evidence_records,
        "partially_supported"
    )

    unsupported_claims = count_claim_status(
        evidence_records,
        "unsupported"
    )

    uncertain_claims = count_claim_status(
        evidence_records,
        "uncertain"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Retrieved passages",
        len(evidence)
    )

    col2.metric(
        "Approved primary records",
        len(primary_evidence)
    )

    col3.metric(
        "Approved secondary records",
        len(secondary_evidence)
    )

    col4.metric(
        "Approved mixed records",
        len(mixed_evidence)
    )

    st.write("**Claim assessment results**")

    status_col1, status_col2, status_col3, status_col4 = (
        st.columns(4)
    )

    status_col1.metric(
        "Supported",
        supported_claims
    )

    status_col2.metric(
        "Partially supported",
        partially_supported_claims
    )

    status_col3.metric(
        "Unsupported",
        unsupported_claims
    )

    status_col4.metric(
        "Uncertain",
        uncertain_claims
    )

    st.metric(
        "Claims approved for synthesis",
        approved_claims
    )

    # --------------------------------------------------------
    # STAGE 5: RESEARCH SYNTHESIS
    # --------------------------------------------------------

    if not synthesis_records:

        st.warning(
            "No claims passed quotation verification and "
            "claim-level evidence assessment."
        )

        st.info(
            "The application will not generate a substantive "
            "synthesis from evidence that has not passed the "
            "approval criteria. Inspect the evidence ledger "
            "and original passages below."
        )

        answer = (
            "A synthesis could not be generated because no claims "
            "passed quotation verification and claim-level "
            "evidence assessment."
        )

    else:

        st.divider()
        st.subheader("Stage 5: Research Synthesis")

        with st.spinner(
            "Research Synthesis Agent is comparing approved evidence..."
        ):

            try:

                answer = synthesis_agent.synthesize(
                    research_question=question,
                    primary_evidence=primary_evidence,
                    secondary_evidence=secondary_evidence,
                    mixed_evidence=mixed_evidence
                )

            except Exception as error:

                st.error(
                    f"Research synthesis failed: {error}"
                )
                st.stop()

    # ========================================================
    # 6. DISPLAY RESEARCH SYNTHESIS
    # ========================================================

    st.divider()
    st.subheader("Research Synthesis")

    st.markdown(answer)

    # ========================================================
    # 7. STRUCTURED EVIDENCE LEDGER
    # ========================================================

    st.divider()
    st.subheader("Structured Evidence Ledger")

    for record in evidence_records:

        citation_type = record.get(
            "citation_type",
            "unclassified"
        )

        evidence_id = record.get(
            "evidence_id",
            "Unknown evidence ID"
        )

        source = record.get(
            "source",
            "Unknown source"
        )

        page = record.get(
            "page",
            "Unknown page"
        )

        with st.expander(
            f"{evidence_id} | {source} | Page {page} | "
            f"{citation_type.replace('_', ' ').title()}"
        ):

            # ------------------------------------------------
            # SOURCE PROVENANCE
            # ------------------------------------------------

            st.write("**Source provenance**")

            st.write("Evidence ID:", evidence_id)
            st.write("Source:", source)
            st.write("PDF page:", page)

            st.write(
                "**Chunk ID:**"
            )

            st.code(
                record.get("chunk_id", "Not available")
            )

            st.write(
                "**Retrieval score:**",
                record.get("retrieval_score", "Not available")
            )

            # ------------------------------------------------
            # STUDY INFORMATION
            # ------------------------------------------------

            st.write("**Study discussed**")

            st.write(
                record.get("study_discussed", [])
            )

            # ------------------------------------------------
            # METHODS
            # ------------------------------------------------

            st.write("**Methods**")

            st.write(
                record.get("methods", [])
            )

            # ------------------------------------------------
            # MODELS AND ARCHITECTURES
            # ------------------------------------------------

            st.write("**Models and architectures**")

            st.write(
                record.get("models_and_architectures", [])
            )

            # ------------------------------------------------
            # PHYSIOLOGICAL SIGNALS
            # ------------------------------------------------

            st.write("**Physiological signals**")

            st.write(
                record.get("physiological_signals", [])
            )

            # ------------------------------------------------
            # BEHAVIOURAL SIGNALS
            # ------------------------------------------------

            st.write("**Behavioural signals**")

            st.write(
                record.get("behavioural_signals", [])
            )

            # ------------------------------------------------
            # FINDINGS
            # ------------------------------------------------

            st.divider()
            st.write(
                "**Findings and claim-level verification**"
            )

            if record.get("findings"):

                for index, finding in enumerate(
                    record["findings"],
                    start=1
                ):

                    st.markdown(
                        f"**Finding {index}**"
                    )

                    st.write(
                        "**Claim:**",
                        finding.get("claim", "")
                    )

                    st.write(
                        "**Supporting quotation:**",
                        finding.get("supporting_quote", "")
                    )

                    if finding.get("quotation_verified") is True:

                        st.success(
                            "Supporting quotation matched "
                            "the retrieved passage."
                        )

                    else:

                        st.warning(
                            "Supporting quotation was not verified."
                        )

                    st.write(
                        "**Claim support status:**",
                        finding.get(
                            "claim_support_status",
                            "not assessed"
                        )
                    )

                    st.write(
                        "**Critic rationale:**",
                        finding.get(
                            "critic_rationale",
                            "Not available."
                        )
                    )

                    st.write(
                        "**Synthesis eligibility:**",
                        finding.get(
                            "synthesis_eligibility",
                            "excluded"
                        )
                    )

                    if finding.get("critic_review_required") is True:

                        st.warning(
                            "This claim requires further review."
                        )

                    st.divider()

            else:

                st.info("No findings extracted.")

            # ------------------------------------------------
            # LIMITATIONS
            # ------------------------------------------------

            st.write(
                "**Limitations and claim-level verification**"
            )

            if record.get("limitations"):

                for index, limitation in enumerate(
                    record["limitations"],
                    start=1
                ):

                    st.markdown(
                        f"**Limitation {index}**"
                    )

                    st.write(
                        "**Claim:**",
                        limitation.get("claim", "")
                    )

                    st.write(
                        "**Supporting quotation:**",
                        limitation.get("supporting_quote", "")
                    )

                    if limitation.get("quotation_verified") is True:

                        st.success(
                            "Supporting quotation matched "
                            "the retrieved passage."
                        )

                    else:

                        st.warning(
                            "Supporting quotation was not verified."
                        )

                    st.write(
                        "**Claim support status:**",
                        limitation.get(
                            "claim_support_status",
                            "not assessed"
                        )
                    )

                    st.write(
                        "**Critic rationale:**",
                        limitation.get(
                            "critic_rationale",
                            "Not available."
                        )
                    )

                    st.write(
                        "**Synthesis eligibility:**",
                        limitation.get(
                            "synthesis_eligibility",
                            "excluded"
                        )
                    )

                    if limitation.get("critic_review_required") is True:

                        st.warning(
                            "This limitation requires further review."
                        )

                    st.divider()

            else:

                st.info("No explicit limitations extracted.")

            # ------------------------------------------------
            # INSUFFICIENT INFORMATION
            # ------------------------------------------------

            st.write("**Insufficient information**")

            st.write(
                record.get(
                    "insufficient_information",
                    []
                )
            )

            # ------------------------------------------------
            # ORIGINAL RETRIEVED PASSAGE
            # ------------------------------------------------

            st.divider()

            st.write("**Original retrieved passage**")

            st.text(
                record.get("passage_text", "")
            )

    # ========================================================
    # 8. ORIGINAL RETRIEVED PASSAGES
    # ========================================================

    st.divider()
    st.subheader("Retrieved Research Passages")

    for number, item in enumerate(
        evidence,
        start=1
    ):

        source = item.get(
            "source",
            "Unknown source"
        )

        page = item.get(
            "page",
            "Unknown page"
        )

        score = item.get(
            "score",
            0.0
        )

        chunk_id = item.get(
            "chunk_id",
            "Not available"
        )

        with st.expander(
            f"{number}. {source} | Page {page} | "
            f"Retrieval score: {score:.4f}"
        ):

            st.write(
                "**Chunk ID:**",
                chunk_id
            )

            st.write(
                item.get("text", "")
            )

    # ========================================================
    # 9. DOWNLOAD RESEARCH REPORT
    # ========================================================

    st.divider()
    st.subheader("Export Research Report")

    report = build_evidence_report(
        research_question=question,
        answer=answer,
        evidence=evidence,
        evidence_records=evidence_records,
        primary_evidence=primary_evidence,
        secondary_evidence=secondary_evidence,
        mixed_evidence=mixed_evidence,
        synthesis_records=synthesis_records
    )

    st.download_button(
        label="Download Research Report",
        data=report,
        file_name="research_synthesis_with_evidence.md",
        mime="text/markdown"
    )
