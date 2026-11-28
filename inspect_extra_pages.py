
from pathlib import Path
import pymupdf

pdf_path = Path("data/papers/Recent-publication.pdf")

with pymupdf.open(pdf_path) as pdf:

    print(f"Total pages: {len(pdf)}")
    print("Inspecting pages 14–93\n")

    for page_number in range(13, len(pdf)):

        page = pdf[page_number]
        text = page.get_text("text").strip()

        print("=" * 80)
        print(f"PAGE {page_number + 1}")
        print("=" * 80)

        if text:
            print(text[:700])
        else:
            print("No extractable text.")
