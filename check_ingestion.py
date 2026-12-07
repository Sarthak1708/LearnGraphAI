from pathlib import Path
from time import perf_counter

from app.ingestion.ingestion_pipeline import ingest_document
from app.utils.file_handler import save_chunks


def main():

    file_paths = [
        "data/uploads/PML_CME_Notes.pdf",
        "data/uploads/sample_ml.pptx"
    ]

    for file_path in file_paths:

        print("\n" + "=" * 60)
        print("LEARNGRAPH AI - UNIFIED INGESTION")
        print("=" * 60)

        print(f"Processing: {file_path}")

        start_time = perf_counter()

        chunks = ingest_document(file_path)

        elapsed_time = perf_counter() - start_time

        chunk_lengths = [
            len(chunk["text"])
            for chunk in chunks
        ]

        print("\nINGESTION STATISTICS")

        print(f"Total chunks: {len(chunks)}")

        print(f"Minimum length: {min(chunk_lengths)}")

        print(f"Maximum length: {max(chunk_lengths)}")

        print(
            f"Average length: "
            f"{sum(chunk_lengths) / len(chunks):.2f}"
        )

        print(f"Processing time: {elapsed_time:.4f} seconds")

        print("\nFIRST THREE CHUNKS")

        for chunk in chunks[:3]:

            print("\n" + "-" * 60)

            print("Metadata:")

            print(chunk["metadata"])

            print("\nText:")

            print(chunk["text"][:500])

        # Verify chunk size
        assert all(
            len(chunk["text"]) <= 1000
            for chunk in chunks
        )

        # Verify unique chunk IDs
        chunk_ids = [
            chunk["metadata"]["chunk_id"]
            for chunk in chunks
        ]

        assert len(chunk_ids) == len(set(chunk_ids))

        # Save separately from existing embedding metadata
        path = Path(file_path)

        output_path = (
            f"data/processed/"
            f"{path.stem}_{path.suffix[1:]}_unified_chunks.json"
        )

        save_chunks(chunks, output_path)

        print("\nAll validation checks passed.")


if __name__ == "__main__":
    main()