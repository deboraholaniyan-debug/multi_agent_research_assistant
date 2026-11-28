import hashlib
import re


REFERENCE_HEADING = re.compile(
    r"^\s*(references|bibliography|works cited|reference list)\s*$",
    re.IGNORECASE | re.MULTILINE
)


def remove_reference_section(text: str) -> tuple[str, bool]:
    """
    Remove the bibliography from a page when a reference heading
    is detected.

    Returns:
        cleaned_text: text before the reference heading
        found_heading: whether a reference heading was detected
    """
    match = REFERENCE_HEADING.search(text)

    if match:
        return text[:match.start()].strip(), True

    return text.strip(), False


def split_into_units(text: str) -> list[str]:
    """Split text into paragraph-sized units."""
    paragraphs = re.split(r"\n\s*\n+", text)

    units = []

    for paragraph in paragraphs:
        paragraph = re.sub(r"\s+", " ", paragraph).strip()

        if paragraph:
            units.append(paragraph)

    return units


def split_long_unit(text: str, chunk_size: int) -> list[str]:
    """Split an unusually long paragraph without exceeding chunk_size."""
    sentences = re.split(r"(?<=[.!?])\s+", text)

    pieces = []
    current = ""

    for sentence in sentences:
        if len(sentence) > chunk_size:
            if current:
                pieces.append(current.strip())
                current = ""

            start = 0
            while start < len(sentence):
                pieces.append(sentence[start:start + chunk_size].strip())
                start += chunk_size

        elif not current:
            current = sentence

        elif len(current) + len(sentence) + 1 <= chunk_size:
            current += " " + sentence

        else:
            pieces.append(current.strip())
            current = sentence

    if current:
        pieces.append(current.strip())

    return pieces


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 900,
    overlap: int = 150
) -> list[dict]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    chunks = []

    # Track papers whose reference sections have already started.
    references_started = set()

    for page in pages:

        source = page["source"]
        page_number = page["page"]
        text = page["text"].strip()

        if not text:
            continue

        # Once a bibliography begins, ignore subsequent pages
        # belonging to that same PDF.
        if source in references_started:
            continue

        text, reference_heading_found = remove_reference_section(text)

        if reference_heading_found:
            references_started.add(source)

        if not text:
            continue

        units = []

        for paragraph in split_into_units(text):
            if len(paragraph) <= chunk_size:
                units.append(paragraph)
            else:
                units.extend(
                    split_long_unit(paragraph, chunk_size)
                )

        # Build chunks from paragraph/sentence units.
        current = []

        for unit in units:

            candidate = " ".join(current + [unit]).strip()

            if len(candidate) <= chunk_size:
                current.append(unit)
                continue

            if current:
                chunk_text = " ".join(current).strip()

                raw_id = (
                    f"{source}:{page_number}:{chunk_text}"
                )

                chunk_id = hashlib.sha1(
                    raw_id.encode("utf-8")
                ).hexdigest()[:12]

                chunks.append({
                    "chunk_id": chunk_id,
                    "source": source,
                    "page": page_number,
                    "text": chunk_text
                })

            # Retain a small amount of preceding context.
            previous = " ".join(current).strip()

            if overlap > 0 and previous:
                overlap_text = previous[-overlap:].strip()
                current = [overlap_text, unit]
            else:
                current = [unit]

            # Handle a unit that exceeds the limit after overlap.
            while len(" ".join(current)) > chunk_size and len(current) > 1:
                current.pop(0)

        if current:
            chunk_text = " ".join(current).strip()

            raw_id = f"{source}:{page_number}:{chunk_text}"

            chunk_id = hashlib.sha1(
                raw_id.encode("utf-8")
            ).hexdigest()[:12]

            chunks.append({
                "chunk_id": chunk_id,
                "source": source,
                "page": page_number,
                "text": chunk_text
            })

    return chunks