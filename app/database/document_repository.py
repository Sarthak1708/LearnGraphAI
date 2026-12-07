from math import isfinite

import numpy as np

from app.database.supabase_client import (
    get_supabase_client
)


SUPPORTED_SOURCE_TYPES = {
    "pdf",
    "pptx",
    "audio",
    "video",
    "youtube"
}

EMBEDDING_DIMENSION = 384


def get_or_create_workspace(name: str) -> str:

    if not name.strip():
        raise ValueError("Workspace name cannot be empty.")

    client = get_supabase_client()

    response = (
        client.table("workspaces")
        .upsert(
            {"name": name.strip()},
            on_conflict="name"
        )
        .execute()
    )

    return response.data[0]["id"]


def get_or_create_document(
    workspace_id: str,
    file_name: str,
    source_type: str = "pdf"
) -> str:

    if source_type not in SUPPORTED_SOURCE_TYPES:

        raise ValueError(
            f"Unsupported source type: {source_type}"
        )

    if not file_name.strip():

        raise ValueError(
            "Document name cannot be empty."
        )

    client = get_supabase_client()

    response = (
        client.table("documents")
        .upsert(
            {
                "workspace_id": workspace_id,
                "file_name": file_name.strip(),
                "source_type": source_type
            },
            on_conflict="workspace_id,file_name"
        )
        .execute()
    )

    return response.data[0]["id"]


def validate_chunk_metadata(metadata: dict) -> None:

    source_type = metadata.get("source_type")

    if source_type not in SUPPORTED_SOURCE_TYPES:

        raise ValueError(
            f"Unsupported source type: {source_type}"
        )

    required_fields = [
        "chunk_id",
        "chunk_index",
        "source"
    ]

    for field in required_fields:

        if field not in metadata:

            raise ValueError(
                f"Missing metadata field: {field}"
            )

    if source_type == "pdf":

        page_number = metadata.get("page_number")

        if not isinstance(page_number, int) or page_number < 1:

            raise ValueError("Invalid PDF page number.")

    elif source_type == "pptx":

        slide_number = metadata.get("slide_number")

        if not isinstance(slide_number, int) or slide_number < 1:

            raise ValueError("Invalid PPTX slide number.")

    elif source_type in {"audio", "video", "youtube"}:

        start_time = metadata.get("start_time")
        end_time = metadata.get("end_time")
        duration = metadata.get("duration")

        values = [start_time, end_time, duration]

        if not all(
            isinstance(value, (int, float))
            and isfinite(value)
            for value in values
        ):

            raise ValueError(
                "Invalid or missing media timestamps."
            )

        if not 0 <= start_time < end_time <= duration:

            raise ValueError(
                "Media timestamps are outside valid bounds."
            )

        if source_type == "youtube":

            if not metadata.get("video_id"):

                raise ValueError("Missing YouTube video ID.")

            if not metadata.get("source_url"):

                raise ValueError("Missing YouTube source URL.")


def store_document_chunks(
    document_id: str,
    chunks: list[dict],
    embeddings: np.ndarray,
    batch_size: int = 50
) -> int:

    if not chunks:

        raise ValueError("No chunks provided.")

    if batch_size <= 0:

        raise ValueError("Batch size must be positive.")

    expected_shape = (
        len(chunks),
        EMBEDDING_DIMENSION
    )

    if embeddings.shape != expected_shape:

        raise ValueError(
            f"Invalid embedding shape: {embeddings.shape}. "
            f"Expected: {expected_shape}"
        )

    if not np.isfinite(embeddings).all():

        raise ValueError(
            "Embeddings contain invalid numerical values."
        )

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):

        raise ValueError(
            "Embeddings must be L2 normalized."
        )

    # Validate all chunks before database writes
    records = []

    for chunk, embedding in zip(chunks, embeddings):

        metadata = chunk["metadata"]

        validate_chunk_metadata(metadata)

        if not chunk["text"].strip():

            raise ValueError("Chunk text cannot be empty.")

        records.append({
            "id": metadata["chunk_id"],
            "document_id": document_id,
            "content": chunk["text"],
            "page_number": metadata.get("page_number"),
            "chunk_index": metadata["chunk_index"],
            "metadata": metadata,
            "embedding": embedding.tolist()
        })

    chunk_ids = [record["id"] for record in records]

    if len(chunk_ids) != len(set(chunk_ids)):

        raise ValueError("Duplicate chunk IDs detected.")

    source_types = {
        record["metadata"]["source_type"]
        for record in records
    }

    source_names = {
        record["metadata"]["source"]
        for record in records
    }

    if len(source_types) != 1 or len(source_names) != 1:

        raise ValueError(
            "All chunks must belong to the same source."
        )

    client = get_supabase_client()

    stored_count = 0

    for start in range(0, len(records), batch_size):

        batch = records[start:start + batch_size]

        client.table("document_chunks").upsert(
            batch,
            on_conflict="id"
        ).execute()

        stored_count += len(batch)

        print(
            f"Stored {stored_count}/{len(records)} chunks"
        )

    return stored_count


def count_document_chunks(document_id: str) -> int:

    client = get_supabase_client()

    response = (
        client.table("document_chunks")
        .select("id", count="exact")
        .eq("document_id", document_id)
        .limit(1)
        .execute()
    )

    return response.count or 0