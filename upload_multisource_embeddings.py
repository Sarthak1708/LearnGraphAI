from pathlib import Path
from time import perf_counter

import numpy as np

from app.utils.file_handler import load_chunks

from app.database.document_repository import (
    get_or_create_workspace,
    get_or_create_document,
    store_document_chunks,
    count_document_chunks,
    validate_chunk_metadata
)

from app.database.supabase_client import (
    get_supabase_client
)


PROCESSED_DIR = Path("data/processed")

WORKSPACE_NAME = "Machine Learning"

SOURCE_TYPES = [
    "pptx",
    "audio",
    "video",
    "youtube"
]

BATCH_SIZE = 50

EMBEDDING_DIMENSION = 384


def load_source_data(source_type):

    metadata_path = (
        PROCESSED_DIR /
        f"multisource_{source_type}_metadata.json"
    )

    embedding_path = (
        PROCESSED_DIR /
        f"multisource_{source_type}_embeddings.npy"
    )

    chunks = load_chunks(str(metadata_path))

    embeddings = np.load(
        embedding_path,
        allow_pickle=False
    )

    if not chunks:
        raise ValueError("No chunks found.")

    if embeddings.shape != (
        len(chunks),
        EMBEDDING_DIMENSION
    ):
        raise ValueError("Embedding shape mismatch.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid embedding values.")

    if not np.allclose(
        np.linalg.norm(embeddings, axis=1),
        1.0,
        atol=1e-5
    ):
        raise ValueError("Embeddings are not normalized.")

    for chunk in chunks:

        metadata = chunk["metadata"]

        validate_chunk_metadata(metadata)

        if metadata["source_type"] != source_type:
            raise ValueError("Source type mismatch.")

        if not chunk["text"].strip():
            raise ValueError("Empty chunk text.")

    chunk_ids = [
        chunk["metadata"]["chunk_id"]
        for chunk in chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs.")

    source_names = {
        chunk["metadata"]["source"]
        for chunk in chunks
    }

    if len(source_names) != 1:
        raise ValueError(
            "Multiple documents detected in one source."
        )

    return chunks, embeddings, source_names.pop()


def main():

    print("=" * 65)
    print("LEARNGRAPH AI - MULTI-SOURCE DATABASE UPLOAD")
    print("=" * 65)

    # Validate all local files before uploading
    prepared_sources = {}

    for source_type in SOURCE_TYPES:

        prepared_sources[source_type] = (
            load_source_data(source_type)
        )

        print(f"{source_type.upper()} validation passed.")

    # Get existing workspace
    workspace_id = get_or_create_workspace(
        WORKSPACE_NAME
    )

    print(f"\nWorkspace: {WORKSPACE_NAME}")
    print(f"Workspace ID: {workspace_id}")

    client = get_supabase_client()

    results = []

    total_start = perf_counter()

    for source_type in SOURCE_TYPES:

        print("\n" + "=" * 65)
        print(f"UPLOADING: {source_type.upper()}")
        print("=" * 65)

        chunks, embeddings, source_name = (
            prepared_sources[source_type]
        )

        print(f"Source: {source_name}")
        print(f"Chunks: {len(chunks)}")
        print(f"Embedding shape: {embeddings.shape}")

        # Register document
        document_id = get_or_create_document(
            workspace_id=workspace_id,
            file_name=source_name,
            source_type=source_type
        )

        print(f"Document ID: {document_id}")

        # Check existing records
        previous_count = count_document_chunks(
            document_id
        )

        print(f"Existing chunks: {previous_count}")

        # Check that existing IDs belong to this upload
        existing = (
            client.table("document_chunks")
            .select("id")
            .eq("document_id", document_id)
            .limit(len(chunks) + 1)
            .execute()
        )

        existing_ids = {
            row["id"]
            for row in existing.data
        }

        incoming_ids = {
            chunk["metadata"]["chunk_id"]
            for chunk in chunks
        }

        if (
            len(existing_ids) != previous_count
            or not existing_ids.issubset(incoming_ids)
        ):
            raise ValueError(
                "Existing document contains different "
                "chunk IDs. Upload stopped to prevent "
                "duplicate or stale records."
            )

        # Upload chunks and embeddings
        start = perf_counter()

        stored_count = store_document_chunks(
            document_id=document_id,
            chunks=chunks,
            embeddings=embeddings,
            batch_size=BATCH_SIZE
        )

        elapsed = perf_counter() - start

        # Verify database count
        database_count = count_document_chunks(
            document_id
        )

        assert stored_count == len(chunks)
        assert database_count == len(chunks)

        # Verify stored IDs
        stored_rows = (
            client.table("document_chunks")
            .select("id")
            .eq("document_id", document_id)
            .limit(len(chunks) + 1)
            .execute()
        )

        stored_ids = {
            row["id"]
            for row in stored_rows.data
        }

        assert stored_ids == incoming_ids

        print(f"\nProcessed chunks: {stored_count}")
        print(f"Database count: {database_count}")

        print(
            f"Net new records: "
            f"{database_count - previous_count}"
        )

        print(f"Upload time: {elapsed:.4f}s")

        print(
            f"Upload throughput: "
            f"{stored_count / elapsed:.2f} chunks/s"
        )

        print("Database validation passed.")

        results.append({
            "source": source_type,
            "chunks": database_count,
            "new_records": (
                database_count - previous_count
            ),
            "time": elapsed
        })

    total_elapsed = perf_counter() - total_start

    print("\n" + "=" * 65)
    print("FINAL DATABASE UPLOAD SUMMARY")
    print("=" * 65)

    for result in results:

        print(
            f"{result['source']:10} | "
            f"Stored: {result['chunks']:3} | "
            f"New: {result['new_records']:3} | "
            f"Time: {result['time']:.4f}s"
        )

    total_chunks = sum(
        result["chunks"]
        for result in results
    )

    total_new = sum(
        result["new_records"]
        for result in results
    )

    print(f"\nTotal sources uploaded: {len(results)}")
    print(f"Total processed vectors: {total_chunks}")
    print(f"Net new database records: {total_new}")
    print(f"Total execution time: {total_elapsed:.4f}s")

    print("\nAll source uploads validated successfully.")


if __name__ == "__main__":

    main()