import re
from collections import Counter
from math import ceil


def normalize_line(line: str) -> str:
    """
    Normalize a line for comparison purposes only.
    """
    return " ".join(line.split())


def detect_repeated_lines(
    pages: list[dict],
    threshold: float = 0.6
) -> set[str]:

    if len(pages) < 3:
        return set()

    counter = Counter()

    for page in pages:

        lines = [
            normalize_line(line)
            for line in page["text"].splitlines()
            if line.strip()
        ]

        # Examine page boundaries
        boundary_lines = lines[:2] + lines[-2:]

        candidates = {
            line for line in boundary_lines
            if 5 <= len(line) <= 150
        }

        counter.update(candidates)

    minimum_frequency = ceil(
        len(pages) * threshold
    )

    return {
        line
        for line, count in counter.items()
        if count >= minimum_frequency
    }


def clean_text(
    text: str,
    repeated_lines: set[str] | None = None
) -> str:

    repeated_lines = repeated_lines or set()

    # Normalize line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("\xa0", " ")

    lines = text.splitlines()

    non_empty_indices = [
        i for i, line in enumerate(lines)
        if line.strip()
    ]

    boundary_indices = set(
        non_empty_indices[:2] +
        non_empty_indices[-2:]
    )

    cleaned_lines = []

    for i, line in enumerate(lines):

        normalized = normalize_line(line)

        if i in boundary_indices:

            # Remove repeated headers and footers
            if normalized in repeated_lines:
                continue

            # Remove labels such as Page 12
            if re.fullmatch(
                r"Page\s+\d+",
                normalized,
                flags=re.IGNORECASE
            ):
                continue

            # Remove labels such as 1 / 98
            if re.fullmatch(
                r"\d+\s*/\s*\d+",
                normalized
            ):
                continue

        # Preserve leading spaces and indentation
        cleaned_lines.append(line.rstrip())

    text = "\n".join(cleaned_lines)

    # Remove dotted table-of-contents leaders
    text = re.sub(
        r"(?:\.[ \t]*){4,}(?=\d+[ \t]*$)",
        " ",
        text,
        flags=re.MULTILINE
    )

    # Remove excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip("\n")


def clean_pages(pages: list[dict]) -> list[dict]:

    repeated_lines = detect_repeated_lines(pages)

    print("Detected repeated headers/footers:")

    for line in sorted(repeated_lines):
        print(f"  - {line}")

    cleaned_pages = []

    for page in pages:

        cleaned_text = clean_text(
            page["text"],
            repeated_lines
        )

        if cleaned_text.strip():

            cleaned_pages.append({
                "text": cleaned_text,
                "metadata": page["metadata"].copy()
            })

    return cleaned_pages