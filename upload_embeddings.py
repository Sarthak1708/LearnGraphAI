import numpy as np

from time import perf_counter

from app.utils.file_handler import load_chunks

from app.database.document_repository import (
    get_or_create_workspace,
    get_or_create_document,
    store_document_chunks,
    count_document_chunks
)


def main():

    print("=" * 60)
    print("LEARNGRAPH AI - DATABASE INGESTION")
    print("=" * 60)

    chunks = load_chunks(
        "data/processed/pml_embedding_metadata.json"
    )

    embeddings = np.load(
        "data/processed/pml_embeddings.npy",
        allow_pickle=False
    )

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)

    if not chunks:
        raise ValueError("No chunks found.")

    if embeddings.shape != (len(chunks), 384):
        raise ValueError("Chunk and embedding mismatch.")

    sources = {
        chunk["metadata"]["source"]
        for chunk in chunks
    }

    if len(sources) != 1:
        raise ValueError(
            "Expected chunks from exactly one document."
        )

    file_name = sources.pop()

    start_time = perf_counter()

    workspace_id = get_or_create_workspace(
        "Machine Learning"
    )

    print("\nWorkspace ID:", workspace_id)

    document_id = get_or_create_document(
        workspace_id=workspace_id,
        file_name=file_name,
        source_type="pdf"
    )

    print("Document ID:", document_id)
    print("Document name:", file_name)

    print("\nUploading chunks and embeddings...")

    total_stored = store_document_chunks(
        document_id=document_id,
        chunks=chunks,
        embeddings=embeddings,
        batch_size=50
    )

    database_count = count_document_chunks(
        document_id
    )

    elapsed_time = perf_counter() - start_time

    print("\n" + "=" * 60)
    print("DATABASE INGESTION STATISTICS")
    print("=" * 60)

    print("Chunks processed:", total_stored)
    print("Database records:", database_count)

    print(
        f"Total ingestion time: "
        f"{elapsed_time:.2f} seconds"
    )

    if database_count != len(chunks):
        raise RuntimeError(
            "Database record count does not match."
        )

    print("\nDatabase ingestion successful!")


if __name__ == "__main__":
    main()