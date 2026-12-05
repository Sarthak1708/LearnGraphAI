import pymupdf
from pathlib import Path


def load_pdf(file_path: str) -> list[dict]:
    """
    Extract text and metadata from each page
    of a PDF document.
    """

    path = Path(file_path)

    # Check whether the file exists
    if not path.is_file():
        raise FileNotFoundError(
            f"PDF file not found: {file_path}"
        )

    # Check file extension
    if path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    pages = []

    # Open the PDF document
    with pymupdf.open(path) as document:

        # Prototype page limit
        if len(document) > 100:
            raise ValueError(
                "PDF exceeds the 100-page prototype limit."
            )

        if document.needs_pass:
            raise ValueError(
                "Password-protected PDFs are not supported."
            )

        for page_number, page in enumerate(document):

            text = page.get_text("text")

            # Skip pages without extractable text
            if not text.strip():
                continue

            pages.append({
                "text": text,
                "metadata": {
                    "source": path.name,
                    "source_type": "pdf",
                    "page_number": page_number + 1
                }
            })

    return pages