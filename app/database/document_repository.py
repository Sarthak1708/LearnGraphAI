import numpy as np

from app.database.supabase_client import get_supabase_client


def get_or_create_workspace(name: str) -> str:

    client = get_supabase_client()

    response = (
        client.table("workspaces")
        .upsert(
            {"name": name},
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

    client = get_supabase_client()

    response = (
        client.table("documents")
        .upsert(
            {
                "workspace_id": workspace_id,
                "file_name": file_name,
                "source_type": source_type
            },
            on_conflict="workspace_id,file_name"
        )
        .execute()
    )

    return response.data[0]["id"]


def store_document_chunks(
    document_id: str,
    chunks: list[dict],
    embeddings: np.ndarray,
    batch_size: int = 50
) -> int:

    if not chunks:
        raise ValueError("No chunks available.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if embeddings.shape != (len(chunks), 384):
        raise ValueError("Invalid embedding matrix shape.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid values.")

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Embeddings are not normalized.")

    client = get_supabase_client()

    total_stored = 0

    for start in range(0, len(chunks), batch_size):

        end = min(start + batch_size, len(chunks))

        records = []

        for index in range(start, end):

            chunk = chunks[index]
            metadata = chunk["metadata"]

            records.append({
                "id": metadata["chunk_id"],
                "document_id": document_id,
                "content": chunk["text"],
                "page_number": metadata.get("page_number"),
                "chunk_index": metadata["chunk_index"],
                "metadata": metadata,
                "embedding": embeddings[index].tolist()
            })

        (
            client.table("document_chunks")
            .upsert(
                records,
                on_conflict="id"
            )
            .execute()
        )

        total_stored += len(records)

        print(
            f"Stored {total_stored}/{len(chunks)} chunks"
        )

    return total_stored


def count_document_chunks(document_id: str) -> int:

    client = get_supabase_client()

    response = (
        client.table("document_chunks")
        .select("id", count="exact")
        .eq("document_id", document_id)
        .limit(1)
        .execute()
    )

    return response.count