
from retrieval.chunking import chunk_pages


sample_pages = [
    {
        "source": "sample_research.pdf",
        "page": 1,
        "text": """
        Multimodal Cognitive Load Estimation

        Cognitive load estimation is an important research problem
        in online learning environments. It helps identify learners
        experiencing excessive mental workload.

        The proposed approach combines facial expressions,
        self-reported NASA-TLX scores, and task performance
        indicators to estimate cognitive load.
        """
    }
]

chunks = chunk_pages(
    sample_pages,
    chunk_size=120,
    overlap=30
)

print(f"Generated chunks: {len(chunks)}")

for index, chunk in enumerate(chunks, start=1):

    print("\n" + "=" * 60)
    print(f"CHUNK {index}")
    print("ID:", chunk["chunk_id"])
    print("Source:", chunk["source"])
    print("Page:", chunk["page"])
    print("Characters:", len(chunk["text"]))
    print("-" * 60)
    print(chunk["text"])
