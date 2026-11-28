from pathlib import Path
import pymupdf

pdf_path = Path("data/papers/Recent-publication.pdf")

with pymupdf.open(pdf_path) as pdf:
    for page_number in range(13, 46):
        page = pdf[page_number]
        text = page.get_text("text").strip()

        print("\n" + "=" * 75)
        print(f"PHYSICAL PAGE {page_number + 1}")
        print("=" * 75)

        lines = [
            line.strip()
            for line in text
            .splitlines()
            if line.strip()
        ]

        for line in lines[:12]:
            print(line)