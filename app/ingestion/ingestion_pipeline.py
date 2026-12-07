import re

from app.ingestion.document_loader import load_document
from app.preprocessing.text_cleaner import clean_pages
from app.preprocessing.chunker import create_chunks
from app.preprocessing.transcript_grouper import (
    group_transcript_segments
)

def clean_pptx_slides(slides: list[dict]) -> list[dict]:

    cleaned_slides = []

    for slide in slides:

        text = slide["text"]

        text = text.replace("\r\n", "\n")
        text = text.replace("\r", "\n")
        text = text.replace("\xa0", " ")
        text = text.replace("\v", "\n")

        lines = text.splitlines()

        # Remove trailing empty lines
        while lines and not lines[-1].strip():
            lines.pop()

        # Remove trailing slide-number pattern
        if lines and re.fullmatch(
            r"\s*\d+\s*/\s*\d+\s*",
            lines[-1]
        ):
            lines.pop()

        text = "\n".join(lines)

        # Remove excessive blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)

        text = text.strip()

        if not text:
            continue

        cleaned_slides.append({
            "text": text,
            "metadata": slide["metadata"].copy()
        })

    return cleaned_slides


def ingest_document(
    file_path: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
    initial_prompt: str | None = None
) -> list[dict]:

    # Step 1: Load source content
    if initial_prompt is None:

        documents = load_document(file_path)

    else:

        documents = load_document(
            file_path,
            initial_prompt=initial_prompt
        )

    if not documents:

        raise ValueError(
            "No readable content found."
        )

    # Step 2: Identify source type
    source_type = documents[0]["metadata"]["source_type"]

    # Step 3: Source-specific preprocessing
    if source_type == "pdf":

        processed_documents = clean_pages(documents)

    elif source_type == "pptx":

        processed_documents = clean_pptx_slides(
            documents
        )

    elif source_type in {"audio", "video","youtube"}:

        processed_documents = group_transcript_segments(
            documents,
            max_chars=chunk_size,
            max_duration=60.0,
            max_gap=10.0,
            overlap_segments=1
        )

    else:

        raise ValueError(
            f"Unsupported source type: {source_type}"
        )

    # Step 4: Validate processed content
    if not processed_documents:

        raise ValueError(
            "No content remaining after preprocessing."
        )

    # Step 5: Generate chunks
    chunks = create_chunks(
        processed_documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    if not chunks:

        raise ValueError(
            "No chunks generated from the document."
        )

    return chunks

    # Load source content
    if initial_prompt is None:

        documents = load_document(file_path)

    else:

        documents = load_document(
            file_path,
            initial_prompt=initial_prompt
        )

    source_type = documents[0]["metadata"][
        "source_type"
    ]

    # Select preprocessing strategy
    if source_type == "pdf":

        cleaned_documents = clean_pages(documents)

    elif source_type == "pptx":

        cleaned_documents = clean_pptx_slides(
            documents
        )

    elif source_type == "audio":

        cleaned_documents = group_transcript_segments(
            documents,
            max_chars=chunk_size,
            max_duration=60,
            max_gap=10,
            overlap_segments=1
        )

    else:

        raise ValueError(
            f"No preprocessing strategy for {source_type}"
        )

    if not cleaned_documents:

        raise ValueError(
            "No content remaining after preprocessing."
        )

    # Common chunking pipeline
    chunks = create_chunks(
        cleaned_documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    if not chunks:

        raise ValueError(
            "No chunks generated from the document."
        )

    return chunks

    # Select source-specific preprocessing
    if source_type == "pdf":

        cleaned_documents = clean_pages(documents)

    elif source_type == "pptx":

        cleaned_documents = clean_pptx_slides(documents)

    else:

        raise ValueError(
            f"No preprocessing strategy for {source_type}"
        )

    if not cleaned_documents:
        raise ValueError(
            "No content remaining after preprocessing."
        )

    chunks = create_chunks(
        cleaned_documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    if not chunks:
        raise ValueError(
            "No chunks generated from the document."
        )

    return chunks