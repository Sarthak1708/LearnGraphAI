from langchain_text_splitters import RecursiveCharacterTextSplitter
from uuid import uuid4


def create_chunks(
    pages: list[dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 150
) -> list[dict]:
    """
    Split cleaned document pages into smaller chunks
    while preserving source metadata.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    # Initialize the text splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = []

    # Process every page independently
    for page in pages:

        page_text = page["text"]

        # Split the page into smaller pieces
        split_texts = splitter.split_text(page_text)

        for index, text in enumerate(split_texts):

            # Preserve the original metadata
            metadata = page["metadata"].copy()

            # Add chunk-specific metadata
            metadata["chunk_index"] = index + 1
            metadata["chunk_id"] = str(uuid4())
            metadata["character_count"] = len(text)

            chunks.append({
                "text": text,
                "metadata": metadata
            })

    return chunks