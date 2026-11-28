
from pathlib import Path
import pymupdf


def extract_pdf(pdf_path: str | Path) -> list[dict]:
    """Extract PDF text while preserving page-level metadata."""

    pdf_path = Path(pdf_path)
    records = []

    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text").strip()

            if text:
                records.append({
                    "source": pdf_path.name,
                    "page": page_number,
                    "text": text
                })

    return records
