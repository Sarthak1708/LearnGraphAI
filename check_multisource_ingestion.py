from pathlib import Path
from time import perf_counter

from app.ingestion.ingestion_pipeline import (
    ingest_document
)

from app.utils.file_handler import save_chunks


def main():

    files = [
        "data/uploads/PML_CME_Notes.pdf",
        "data/uploads/sample_ml.pptx",
        "data/uploads/sample_gradient_descent.mp3",
        "data/uploads/overfitting_vs_underfitting_sample.mp4"
    ]

    total_chunks = 0
    total_processing_time = 0

    print("=" * 65)
    print("LEARNGRAPH AI - MULTISOURCE INGESTION")
    print("=" * 65)

    for file_path in files:

        path = Path(file_path)

        print("\n" + "=" * 65)
        print(f"Processing: {path.name}")
        print("=" * 65)

        start = perf_counter()

        if path.suffix.lower() == ".mp3":

            chunks = ingest_document(
                file_path,
                initial_prompt=(
                    "A machine learning lecture about "
                    "gradient descent, optimization, "
                    "learning rates, momentum and Adam."
                )
            )

        else:

            chunks = ingest_document(file_path)

        elapsed = perf_counter() - start

        source_type = chunks[0]["metadata"]["source_type"]

        lengths = [
            len(chunk["text"])
            for chunk in chunks
        ]

        print(f"Source type: {source_type}")
        print(f"Total chunks: {len(chunks)}")
        print(f"Minimum length: {min(lengths)}")
        print(f"Maximum length: {max(lengths)}")
        print(
            f"Average length: "
            f"{sum(lengths) / len(lengths):.2f}"
        )
        print(f"Processing time: {elapsed:.4f}s")

        # Common validation
        assert len(chunks) > 0

        assert all(
            len(chunk["text"]) <= 1000
            for chunk in chunks
        )

        chunk_ids = {
            chunk["metadata"]["chunk_id"]
            for chunk in chunks
        }

        assert len(chunk_ids) == len(chunks)

        # Source-specific validation
        for chunk in chunks:

            metadata = chunk["metadata"]

            assert metadata["source_type"] == source_type

            if source_type == "pdf":

                assert metadata["page_number"] >= 1

            elif source_type == "pptx":

                assert metadata["slide_number"] >= 1

            elif source_type in {"audio", "video"}:

                assert (
                    0 <= metadata["start_time"]
                    <= metadata["end_time"]
                    <= metadata["duration"]
                )

        print("\nFirst chunk metadata:")

        print(chunks[0]["metadata"])

        print("\nFirst chunk preview:")

        print(chunks[0]["text"][:500])

        # Save processed chunks
        output_path = (
            f"data/processed/"
            f"{path.stem}_{source_type}_chunks.json"
        )

        save_chunks(chunks, output_path)

        total_chunks += len(chunks)
        total_processing_time += elapsed

        print("\nAll validation checks passed.")

    print("\n" + "=" * 65)
    print("MULTISOURCE INGESTION SUMMARY")
    print("=" * 65)

    print(f"Total sources processed: {len(files)}")
    print(f"Total chunks generated: {total_chunks}")
    print(
        f"Total processing time: "
        f"{total_processing_time:.4f}s"
    )

    print("\nAll sources processed successfully.")


if __name__ == "__main__":
    main()