from time import perf_counter

from app.ingestion.ingestion_pipeline import ingest_document

from app.utils.file_handler import save_chunks


def main():

    sources = [
        {
            "name": "PDF",
            "path": "data/uploads/PML_CME_Notes.pdf"
        },
        {
            "name": "PPTX",
            "path": "data/uploads/sample_ml.pptx"
        },
        {
            "name": "Audio",
            "path": "data/uploads/sample_gradient_descent.mp3",
            "prompt": (
                "A machine learning lecture about gradient "
                "descent, optimization, learning rates, "
                "momentum and Adam."
            )
        },
        {
            "name": "Video",
            "path": (
                "data/uploads/"
                "overfitting_vs_underfitting_sample.mp4"
            )
        },
        {
            "name": "YouTube",
            "path": "https://youtu.be/wtDDjBOfTZo"
        }
    ]

    results = []

    total_start = perf_counter()

    print("=" * 65)
    print("LEARNGRAPH AI - FIVE SOURCE INGESTION")
    print("=" * 65)

    for source in sources:

        print(f"\nProcessing: {source['name']}")
        print("-" * 65)

        try:

            start = perf_counter()

            chunks = ingest_document(
                source["path"],
                initial_prompt=source.get("prompt")
            )

            elapsed = perf_counter() - start

            assert len(chunks) > 0

            assert all(
                0 < len(chunk["text"]) <= 1000
                for chunk in chunks
            )

            chunk_ids = [
                chunk["metadata"]["chunk_id"]
                for chunk in chunks
            ]

            assert len(chunk_ids) == len(set(chunk_ids))

            for chunk in chunks:

                metadata = chunk["metadata"]

                source_type = metadata["source_type"]

                assert source_type == source["name"].lower()

                if source_type == "pdf":

                    assert metadata["page_number"] >= 1

                elif source_type == "pptx":

                    assert metadata["slide_number"] >= 1

                elif source_type in {
                    "audio",
                    "video",
                    "youtube"
                }:

                    assert (
                        0 <= metadata["start_time"]
                        <= metadata["end_time"]
                        <= metadata["duration"]
                    )

                if source_type == "youtube":

                    assert metadata["video_id"] == (
                        "wtDDjBOfTZo"
                    )

                    assert metadata["source_url"] == (
                        "https://www.youtube.com/watch"
                        "?v=wtDDjBOfTZo"
                    )

            lengths = [
                len(chunk["text"])
                for chunk in chunks
            ]

            print(f"Chunks: {len(chunks)}")
            print(f"Minimum length: {min(lengths)}")
            print(f"Maximum length: {max(lengths)}")

            print(
                f"Average length: "
                f"{sum(lengths) / len(lengths):.2f}"
            )

            print(f"Processing time: {elapsed:.4f}s")

            print(
                f"First chunk metadata: "
                f"{chunks[0]['metadata']}"
            )

            output_path = (
                f"data/processed/"
                f"unified_{source['name'].lower()}_chunks.json"
            )

            save_chunks(chunks, output_path)

            results.append({
                "source": source["name"],
                "status": "PASS",
                "chunks": len(chunks),
                "time": elapsed
            })

        except Exception as error:

            print(f"Error: {type(error).__name__}")
            print(str(error))

            results.append({
                "source": source["name"],
                "status": "FAIL",
                "chunks": 0,
                "time": 0
            })

    total_elapsed = perf_counter() - total_start

    print("\n" + "=" * 65)
    print("FINAL INGESTION SUMMARY")
    print("=" * 65)

    for result in results:

        print(
            f"{result['source']:10} | "
            f"{result['status']:5} | "
            f"Chunks: {result['chunks']:4} | "
            f"Time: {result['time']:.4f}s"
        )

    passed = sum(
        result["status"] == "PASS"
        for result in results
    )

    total_chunks = sum(
        result["chunks"]
        for result in results
    )

    print(f"\nSources passed: {passed}/{len(sources)}")
    print(f"Total chunks: {total_chunks}")
    print(f"Total execution time: {total_elapsed:.4f}s")

    if passed == len(sources):

        print("\nAll five source types validated successfully.")

    else:

        raise SystemExit(1)


if __name__ == "__main__":

    main()