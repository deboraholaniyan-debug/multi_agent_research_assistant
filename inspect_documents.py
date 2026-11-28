
from pathlib import Path
import pymupdf

files = [
    Path("data/papers/Recent-publication.pdf"),
    Path(
        "data/papers/"
        "Applied Computational Intelligence and Soft Computing - "
        "2026 - Olaniyan - Contactless Multimodal Cognitive Load Estimation.pdf"
    )
]

for pdf_path in files:
    print("\n" + "=" * 90)
    print(f"FILE: {pdf_path.name}")

    with pymupdf.open(pdf_path) as pdf:
        print(f"Number of pages: {len(pdf)}")
        print(f"Metadata: {pdf.metadata}")

        first_page_text = pdf[0].get_text("text")

        print("\nFIRST PAGE:")
        print(first_page_text[:1800])
