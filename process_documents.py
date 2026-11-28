
from config import (
    DATA_DIR,
    INDEX_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)

from retrieval.document_loader import extract_pdf
from retrieval.chunking import chunk_pages
from retrieval.indexing import ResearchVectorStore


def main():

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    print(f"Found {len(pdf_files)} PDF files.")

    if not pdf_files:
        print("No PDFs found.")
        return

    all_pages = []

    for pdf_file in pdf_files:

        print(f"\nProcessing: {pdf_file.name}")

        try:
            pages = extract_pdf(pdf_file)
            all_pages.extend(pages)

            print(f"Extracted {len(pages)} pages.")

        except Exception as error:
            print(f"Error processing {pdf_file.name}: {error}")

    print(f"\nTotal extracted pages: {len(all_pages)}")

    chunks = chunk_pages(
        all_pages,
        chunk_size=CHUNK_SIZE,
        overlap=CHUNK_OVERLAP
    )

    print(f"Total generated chunks: {len(chunks)}")

    vector_store = ResearchVectorStore(INDEX_DIR)

    vector_store.build_index(chunks)

    print("\nDocument indexing completed successfully.")


if __name__ == "__main__":
    main()
