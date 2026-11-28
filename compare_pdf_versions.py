
from pathlib import Path
import pymupdf
import hashlib


files = [
    Path("data/papers/Recent-publication.pdf"),
    Path(
        "data/papers/"
        "Applied Computational Intelligence and Soft Computing - "
        "2026 - Olaniyan - Contactless Multimodal Cognitive Load Estimation.pdf"
    )
]


def extract_page_hashes(pdf_path):
    page_hashes = []

    with pymupdf.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            normalized_text = " ".join(text.split())

            page_hash = hashlib.sha256(
                normalized_text.encode("utf-8")
            ).hexdigest()

            page_hashes.append({
                "page": page_number,
                "hash": page_hash,
                "characters": len(normalized_text)
            })

    return page_hashes


results = {}

for file in files:
    results[file.name] = extract_page_hashes(file)

    print(f"\n{file.name}")
    print(f"Pages: {len(results[file.name])}")

    for page in results[file.name]:
        print(
            f"Page {page['page']:>3}: "
            f"{page['characters']:>6} characters"
        )


print("\n" + "=" * 80)
print("COMPARING IDENTICAL PAGES")
print("=" * 80)

first, second = files

hashes_first = {
    item["hash"]: item["page"]
    for item in results[first.name]
}

hashes_second = {
    item["hash"]: item["page"]
    for item in results[second.name]
}

matches = []

for page_hash, page_number in hashes_first.items():
    if page_hash in hashes_second:
        matches.append((
            page_number,
            hashes_second[page_hash]
        ))

print(f"\nIdentical page matches: {len(matches)}")

for page_a, page_b in matches:
    print(
        f"{first.name} page {page_a} "
        f"<-> {second.name} page {page_b}"
    )
