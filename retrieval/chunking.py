
import hashlib
import re


# Detect standalone reference headings.
REFERENCE_HEADING = re.compile(
    r"^\s*(?:(?:\d+(?:\.\d+)*|[IVXLCDM]+)[.)]?\s*)?"
    r"(references|bibliography|works\s+cited|reference\s+list)"
    r"\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE
)


# Detect inline reference headings, such as:
# "ACKNOWLEDGEMENT ... REFERENCE 1) Author..."
INLINE_REFERENCE_HEADING = re.compile(
    r"\b(?:references?|bibliography|works\s+cited|reference\s+list)"
    r"\s*:?\s*(?=(?:\d+\s*[.)]|\[\s*\d+\s*\]))",
    re.IGNORECASE
)


# Remove only explicit administrative declarations.
# Dataset availability information is deliberately preserved.
ADMINISTRATIVE_PATTERNS = [
    re.compile(
        r"\b(?:no funding was received"
        r"|this research received no external funding"
        r"|the authors received no funding"
        r"|no external funding was received)"
        r"(?:\s+for this manuscript)?\.?",
        re.IGNORECASE
    ),
    re.compile(
        r"\b(?:the authors declare no conflicts? of interest"
        r"|the authors declare no competing interests"
        r"|the authors have no competing interests"
        r"|there are no conflicts? of interest"
        r"|the authors report no conflicts? of interest)"
        r"\.?",
        re.IGNORECASE
    ),
]


def remove_reference_section(text: str) -> tuple[str, bool]:
    """
    Remove reference-list content.

    Supports:
    - Standalone headings, such as REFERENCES.
    - Numbered headings, such as VI. REFERENCES.
    - Inline headings, such as ACKNOWLEDGEMENT ... REFERENCE 1).

    Returns:
        tuple[str, bool]:
            Cleaned text and whether a reference heading was detected.
    """
    matches = []

    standalone_match = REFERENCE_HEADING.search(text)

    if standalone_match:
        matches.append(standalone_match.start())

    inline_match = INLINE_REFERENCE_HEADING.search(text)

    if inline_match:
        matches.append(inline_match.start())

    if not matches:
        return text.strip(), False

    cutoff = min(matches)

    return text[:cutoff].strip(), True


def remove_administrative_statements(text: str) -> str:
    """
    Remove explicit funding and competing-interest declarations.

    Preserve dataset descriptions, data availability statements,
    methodology, findings and other substantive research content.
    """
    cleaned = text

    for pattern in ADMINISTRATIVE_PATTERNS:
        cleaned = pattern.sub("", cleaned)

    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    return cleaned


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
                pieces.append(
                    sentence[start:start + chunk_size].strip()
                )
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
    """
    Convert extracted PDF pages into searchable chunks.

    Each chunk retains its source filename, page number and
    deterministic identifier.

    Once a reference heading is detected, subsequent pages
    from that source are excluded.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap")

    chunks = []

    references_started = set()

    for page in pages:

        source = page["source"]
        page_number = page["page"]
        text = page["text"].strip()

        if not text:
            continue

        # Ignore pages following the beginning of the
        # bibliography for the same source.
        if source in references_started:
            continue

        # Remove references and detect whether a heading
        # was found. The Boolean controls subsequent pages.
        text, reference_heading_found = remove_reference_section(text)

        if reference_heading_found:
            references_started.add(source)

        if not text:
            continue

        # Remove explicit administrative declarations.
        text = remove_administrative_statements(text)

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

            previous = " ".join(current).strip()

            if overlap > 0 and previous:
                overlap_text = previous[-overlap:].strip()
                current = [overlap_text, unit]

            else:
                current = [unit]

            # Ensure the new chunk does not exceed chunk_size.
            while (
                len(" ".join(current)) > chunk_size
                and len(current) > 1
            ):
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
