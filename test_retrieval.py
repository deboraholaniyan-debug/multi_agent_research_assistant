
from config import INDEX_DIR, TOP_K
from retrieval.indexing import ResearchVectorStore


def main():
    vector_store = ResearchVectorStore(INDEX_DIR)

    query = (
    "What computational methods, machine learning models, "
    "deep learning architectures and physiological or "
    "behavioural signals are used to estimate cognitive load "
    "in online learning and virtual classroom environments?"
    )

    print("\nResearch question:")
    print(query)

    print("\nSearching research papers...\n")

    results = vector_store.search(query, top_k=TOP_K)

    if not results:
        print("No relevant passages found.")
        return

    for rank, result in enumerate(results, start=1):
        print("=" * 80)
        print(f"RESULT {rank}")
        print(f"Source: {result['source']}")
        print(f"Page: {result['page']}")
        print(f"Similarity score: {result['score']:.4f}")
        print("-" * 80)
        print(result["text"])
        print()


if __name__ == "__main__":
    main()
