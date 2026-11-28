# Evidence-Governed Multi-Agent Research Assistant

**A provenance-aware AI framework for scientific literature analysis, evidence verification and research synthesis.**

The Evidence-Governed Multi-Agent Research Assistant is an AI-powered research support system designed to facilitate the analysis of scientific literature through document retrieval, structured evidence extraction, claim-level verification and evidence-grounded synthesis.

The framework combines Retrieval-Augmented Generation (RAG), vector-based semantic search and specialised AI agents to transform unstructured scientific documents into structured, traceable and verifiable research evidence.

Unlike conventional research assistants that primarily generate responses from retrieved documents, this framework incorporates an evidence verification workflow in which extracted claims are assessed against their original textual sources before they become eligible for synthesis.

---

## Key Features

- **Scientific Document Processing:** Extracts textual content from PDF research documents and organises it into searchable passages.
- **Semantic Information Retrieval:** Uses sentence-transformer embeddings and FAISS for similarity-based retrieval of relevant research evidence.
- **Structured Evidence Extraction:** Identifies research methods, machine learning models, deep learning architectures, physiological signals, behavioural signals, findings and study limitations.
- **Quotation Verification:** Checks whether extracted supporting quotations occur in the original retrieved passages.
- **Claim-Level Evidence Assessment:** Evaluates individual claims against their supporting passages through a dedicated evidence critic agent.
- **Evidence-Governed Synthesis:** Generates research synthesis from claims that satisfy the verification and assessment requirements.
- **Source Provenance:** Retains document identifiers, source information, page references and evidence identifiers throughout the processing workflow.
- **Evidence Ledger:** Maintains structured records of extracted claims, supporting quotations and verification outcomes.
- **Automated Testing:** Includes unit tests covering document chunking, evidence analysis, evidence criticism and research synthesis.

## System Architecture

The framework adopts a modular multi-agent architecture in which each component performs a defined responsibility within the research workflow.

### Processing Pipeline

1. **Document ingestion:** Scientific PDF documents are submitted for processing.
2. **Text extraction and chunking:** Document contents are extracted and divided into manageable passages while retaining document and page metadata.
3. **Embedding generation:** Text passages are converted into semantic vector representations.
4. **Vector indexing:** FAISS organises the embeddings for efficient similarity-based retrieval.
5. **Evidence retrieval:** Relevant passages are retrieved in response to a research question.
6. **Evidence analysis:** The Evidence Analysis Agent extracts structured claims and supporting quotations.
7. **Quotation verification:** Extracted quotations are checked against the original retrieved passages.
8. **Evidence criticism:** The Evidence Critic Agent evaluates the relationship between each claim and its supporting evidence.
9. **Evidence eligibility assessment:** Claims are assessed for their suitability for downstream synthesis.
10. **Research synthesis:** The Research Synthesis Agent develops an evidence-grounded response using eligible claims and their associated provenance.

### Architecture Overview

```mermaid
flowchart TD
    A[Scientific PDF Documents] --> B[Document Processing]
    B --> C[Text Extraction and Chunking]
    C --> D[Embedding Generation]
    D --> E[FAISS Vector Index]

    F[Research Question] --> G[Semantic Retrieval]
    E --> G

    G --> H[Evidence Analysis Agent]
    H --> I[Quotation Verification]
    I --> J[Evidence Critic Agent]
    J --> K[Claim Eligibility Assessment]
    K --> L[Research Synthesis Agent]

    L --> M[Evidence-Grounded Research Output]
    H --> N[Evidence Ledger]
    J --> N
    L --> N
```

## Multi-Agent Components

### 1. Evidence Analysis Agent

The Evidence Analysis Agent processes retrieved scientific passages and extracts structured research information.

Its extraction categories include:

- Research methods
- Machine learning models and architectures
- Physiological signals
- Behavioural signals
- Research findings
- Study limitations

The agent also identifies studies discussed within retrieved passages and captures supporting quotations for extracted claims.

### 2. Evidence Critic Agent

The Evidence Critic Agent independently assesses extracted claims against their associated evidence.

It evaluates whether the supporting passage adequately substantiates each claim and assigns an assessment status:

- `supported`
- `partially_supported`
- `unsupported`
- `uncertain`

The agent also provides an assessment rationale and determines the claim's eligibility for synthesis.

### 3. Research Synthesis Agent

The Research Synthesis Agent develops structured research responses using evidence that has passed the required verification and assessment stages.

The synthesis workflow preserves the relationship between claims, supporting quotations, evidence identifiers and source references.

## Evidence Governance

Evidence governance is a central design principle of the framework.

Each extracted evidence record retains information about its source, document, page and supporting passage. Individual claims are assessed rather than treating an entire retrieved document as automatically reliable evidence.

The synthesis stage applies explicit eligibility conditions:

- The supporting quotation must be verified.
- The evidence critic must classify the claim as supported.
- The claim must satisfy the required synthesis eligibility status.
- The claim must retain valid evidence and source provenance.

This approach provides traceability between generated research statements and the scientific documents from which their supporting evidence was extracted.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| Language model integration | Ollama |
| Semantic embeddings | Sentence Transformers |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector database/index | FAISS |
| Document format | PDF |
| Testing framework | Python unittest |
| Version control | Git and GitHub |

## Project Structure

```text
multi_agent_research_assistant/
│
├── agents/
│   ├── evidence_analysis.py
│   ├── evidence_critic.py
│   └── research_synthesis.py
│
├── retrieval/
│   └── chunking.py
│
├── tests/
│   ├── test_chunking.py
│   ├── test_evidence_analysis.py
│   ├── test_evidence_critic.py
│   └── test_research_synthesis.py
│
├── vector_store/
│   ├── chunks.json
│   └── index.faiss
│
├── app.py
├── process_documents.py
├── test_retrieval.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- Ollama
- An Ollama-compatible language model configured for the application

### 1. Clone the repository

```bash
