
from pathlib import Path
import pymupdf

pdf_path = Path("data/papers/Recent-publication.pdf")

with pymupdf.open(pdf_path) as pdf:

    for index, page in enumerate(pdf):

        text = page.get_text("text").strip()
        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        print("\n" + "=" * 75)
        print(f"PHYSICAL PAGE {index + 1}")
        print("=" * 75)

        # Print the first 12 non-empty lines to identify the article.
        for line in lines[:12]:
            print(line[:180])

