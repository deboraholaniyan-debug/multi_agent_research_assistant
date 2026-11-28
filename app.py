
import json
import streamlit as st

from config import INDEX_DIR, TOP_K
from retrieval.indexing import ResearchVectorStore
from agents.ollama_client import OllamaClient
from agents.evidence_analysis import EvidenceAnalysisAgent


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Multi-Agent Scientific Research Assistant",
    page_icon="🔬",
    layout="wide"
)

st.title("🔬 Multi-Agent Scientific Research Assistant")

st.write(
    "An evidence-based research assistant that retrieves scientific "
    "literature, extracts traceable evidence and generates "
    "research-grounded syntheses."
)


# ==========================================
# 2. INITIALISE COMPONENTS
# ==========================================

@st.cache_resource
def load_components():

    vector_store = ResearchVectorStore(INDEX_DIR)
    vector_store.load_index()

    llm = OllamaClient(model="qwen2.5:3b")
    evidence_agent = EvidenceAnalysisAgent(llm)

    return vector_store, llm, evidence_agent


try:
    vector_store, llm, evidence_agent = load_components()

    st.success(
        f"Research library loaded: {len(vector_store.chunks)} passages"
    )

except Exception as error:
    st.error(f"Initialisation failed: {error}")
    st.stop()


# ==========================================
# 3. RESEARCH QUESTION
# ==========================================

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


# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

def prepare_verified_evidence(evidence_records):
    """
    Retain only findings and limitations whose supporting quotations
    have been matched against their original retrieved passages.

    Primary and secondary evidence are kept separate.
    """

    synthesis_records = []

    for record in evidence_records:

        verified_findings = [
            item
            for item in record.get("findings", [])
            if item.get("quotation_verified") is True
        ]

        verified_limitations = [
            item
            for item in record.get("limitations", [])
            if item.get("quotation_verified") is True
        ]

        # Exclude records without verified claims.
        if not verified_findings and not verified_limitations:
            continue

        synthesis_records.append({
            "evidence_id": record["evidence_id"],
            "source": record["source"],
            "page": record["page"],
            "citation_type": record.get(
                "citation_type",
                "unclassified"
            ),
            "findings": verified_findings,
            "limitations": verified_limitations
        })

    primary_evidence = [
        item
        for item in synthesis_records
        if item["citation_type"] == "primary_evidence"
    ]

    secondary_evidence = [
        item
        for item in synthesis_records
        if item["citation_type"] == "secondary_citation"
    ]

    return primary_evidence, secondary_evidence, synthesis_records


def build_synthesis_prompt(
    research_question,
    primary_evidence,
    secondary_evidence
):
    """
    Construct a synthesis prompt using only verified evidence.
    """

    structured_context = {
        "primary_evidence": primary_evidence,
        "secondary_evidence": secondary_evidence
    }

    return f"""
You are a scientific literature synthesis assistant.

Your task is to produce a concise, academically rigorous synthesis
using only the verified evidence supplied below.

RESEARCH QUESTION:
{research_question}

VERIFIED STRUCTURED EVIDENCE:
{json.dumps(structured_context, ensure_ascii=False, indent=2)}

REQUIRED SYNTHESIS STRUCTURE:

1. Research methods and computational models
2. Physiological and behavioural signals
3. Main findings
4. Comparison of approaches
5. Reported limitations and research gaps

STRICT EVIDENCE RULES:

1. Use only the supplied verified evidence.

2. Every substantive research claim must include its evidence ID,
   exact source filename and PDF page number.

3. Cite evidence using this format:
   [E001, filename.pdf, p. 5]

4. Treat primary evidence as information reported by the original
   research paper.

5. Treat secondary evidence only as information that the source
   paper discusses about other research. Do not present it as an
   independently examined original study.

6. Do not invent authors, publication years, research methods,
   models, architectures, signals, datasets, metrics or findings.

7. Do not infer physiological or behavioural signals from the
   mere mention of a multimodal dataset.

8. Do not turn associations into causal relationships.

9. If the supplied evidence does not identify a method, model,
   signal or finding, explicitly state that the retrieved evidence
   does not provide sufficient information.

10. Do not use unverified information.

11. Do not claim that two studies use comparable approaches unless
    the supplied evidence explicitly supports that comparison.

12. Distinguish established findings from contextual observations.

13. Use concise academic prose.

14. Complete all sections. Do not leave sentences unfinished.

IMPORTANT:
The absence of evidence in the supplied passages must not be
interpreted as proof that a method, model or signal was not used
in the original study.
"""


# ==========================================
# 5. RESEARCH WORKFLOW
# ==========================================

if st.button("Generate Research Synthesis", type="primary"):

    if not question.strip():
        st.warning("Please enter a research question.")
        st.stop()

    # --------------------------------------
    # STAGE 1: LITERATURE RETRIEVAL
    # --------------------------------------

    with st.spinner("Retrieving relevant research passages..."):

        try:
            evidence = vector_store.search(
                question,
                top_k=top_k
            )

        except Exception as error:
            st.error(f"Retrieval failed: {error}")
            st.stop()

    if not evidence:
        st.warning("No relevant evidence was retrieved.")
        st.stop()

    st.success(
        f"Retrieved {len(evidence)} relevant research passages."
    )

    # --------------------------------------
    # STAGE 2: EVIDENCE ANALYSIS
    # --------------------------------------

    with st.spinner("Extracting structured scientific evidence..."):

        try:
            evidence_records = evidence_agent.analyse(evidence)

        except Exception as error:
            st.error(f"Evidence analysis failed: {error}")
            st.stop()

    if not evidence_records:
        st.warning("No evidence records were generated.")
        st.stop()

    # --------------------------------------
    # STAGE 3: VERIFIED EVIDENCE FILTERING
    # --------------------------------------

    (
        primary_evidence,
        secondary_evidence,
        synthesis_records
    ) = prepare_verified_evidence(evidence_records)

    st.divider()
    st.subheader("Evidence Verification Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Retrieved passages",
        len(evidence)
    )

    col2.metric(
        "Verified primary records",
        len(primary_evidence)
    )

    col3.metric(
        "Verified secondary records",
        len(secondary_evidence)
    )

    if not synthesis_records:

        st.warning(
            "No findings or limitations with verified supporting "
            "quotations were available. A literature synthesis "
            "cannot be generated from the current evidence."
        )

        st.info(
            "Inspect the evidence ledger and original passages "
            "below to identify claims requiring manual verification."
        )

        answer = (
            "A synthesis could not be generated because none of the "
            "extracted findings or limitations had verified supporting "
            "quotations in the retrieved passages."
        )

    else:

        # --------------------------------------
        # STAGE 4: SYNTHESIS PROMPT
        # --------------------------------------

        prompt = build_synthesis_prompt(
            research_question=question,
            primary_evidence=primary_evidence,
            secondary_evidence=secondary_evidence
        )

        # --------------------------------------
        # STAGE 5: SCIENTIFIC SYNTHESIS
        # --------------------------------------

        with st.spinner(
            "Generating evidence-grounded synthesis with Qwen..."
        ):

            try:
                answer = llm.generate(prompt)

            except Exception as error:
                st.error(f"Synthesis generation failed: {error}")
                st.stop()

    # ======================================
    # 6. DISPLAY RESEARCH SYNTHESIS
    # ======================================

    st.divider()
    st.subheader("Research Synthesis")
    st.markdown(answer)

    # ======================================
    # 7. DISPLAY EVIDENCE LEDGER
    # ======================================

    st.divider()
    st.subheader("Structured Evidence Ledger")

    for record in evidence_records:

        citation_type = record.get(
            "citation_type",
            "unclassified"
        )

        with st.expander(
            f"{record['evidence_id']} | "
            f"{record['source']} | "
            f"Page {record['page']} | "
            f"{citation_type.replace('_', ' ').title()}"
        ):

            st.write("**Study discussed**")
            st.write(record.get("study_discussed", []))

            st.write("**Methods**")
            st.write(record.get("methods", []))

            st.write("**Models and architectures**")
            st.write(record.get("models_and_architectures", []))

            st.write("**Physiological signals**")
            st.write(record.get("physiological_signals", []))

            st.write("**Behavioural signals**")
            st.write(record.get("behavioural_signals", []))

            # ----------------------------------
            # FINDINGS
            # ----------------------------------

            st.write("**Findings and quotation verification**")

            if record.get("findings"):

                for finding in record["findings"]:

                    st.write("Claim:", finding.get("claim", ""))

                    st.write(
                        "Supporting quotation:",
                        finding.get("supporting_quote", "")
                    )

                    if finding.get("quotation_verified") is True:
                        st.success(
                            "Supporting quotation matched to the passage."
                        )
                    else:
                        st.warning(
                            "Supporting quotation was not matched. "
                            "Excluded from synthesis."
                        )

            else:
                st.info("No findings extracted.")

            # ----------------------------------
            # LIMITATIONS
            # ----------------------------------

            st.write(
                "**Limitations and quotation verification**"
            )

            if record.get("limitations"):

                for limitation in record["limitations"]:

                    st.write(
                        "Claim:",
                        limitation.get("claim", "")
                    )

                    st.write(
                        "Supporting quotation:",
                        limitation.get("supporting_quote", "")
                    )

                    if limitation.get("quotation_verified") is True:
                        st.success(
                            "Supporting quotation matched to the passage."
                        )
                    else:
                        st.warning(
                            "Supporting quotation was not matched. "
                            "Excluded from synthesis."
                        )

            else:
                st.info("No explicit limitations extracted.")

            # ----------------------------------
            # INSUFFICIENT INFORMATION
            # ----------------------------------

            st.write("**Insufficient information**")
            st.write(
                record.get("insufficient_information", [])
            )

            # ----------------------------------
            # ORIGINAL PASSAGE
            # ----------------------------------

            st.write("**Original retrieved passage**")
            st.text(record.get("passage_text", ""))

    # ======================================
    # 8. ORIGINAL RETRIEVED PASSAGES
    # ======================================

    st.divider()
    st.subheader("Retrieved Research Passages")

    for number, item in enumerate(evidence, start=1):

        with st.expander(
            f"{number}. {item['source']} | "
            f"Page {item['page']} | "
            f"Retrieval score: {item['score']:.4f}"
        ):

            st.write(item["text"])

    # ======================================
    # 9. DOWNLOAD RESEARCH REPORT
    # ======================================

    report = f"""# Scientific Research Synthesis

## Research Question

{question}

## Research Synthesis

{answer}

## Evidence Verification Summary

- Retrieved passages: {len(evidence)}
- Verified primary records: {len(primary_evidence)}
- Verified secondary records: {len(secondary_evidence)}
- Total records used in synthesis: {len(synthesis_records)}

## Verified Primary Evidence

{json.dumps(primary_evidence, ensure_ascii=False, indent=2)}

## Verified Secondary Evidence

{json.dumps(secondary_evidence, ensure_ascii=False, indent=2)}

## Complete Evidence Ledger

{json.dumps(evidence_records, ensure_ascii=False, indent=2)}
"""

    st.download_button(
        label="Download Research Report",
        data=report,
        file_name="research_synthesis_with_evidence.md",
        mime="text/markdown"
    )
