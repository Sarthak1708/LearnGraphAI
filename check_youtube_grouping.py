from time import perf_counter

from app.utils.file_handler import (
    load_chunks,
    save_chunks
)

from app.preprocessing.transcript_grouper import (
    group_transcript_segments
)

from app.preprocessing.chunker import create_chunks


def main():

    print("=" * 65)
    print("LEARNGRAPH AI - YOUTUBE TRANSCRIPT GROUPING")
    print("=" * 65)

    # Step 1: Load previously extracted transcript
    input_path = (
        "data/processed/"
        "youtube_wtDDjBOfTZo_transcript.json"
    )

    segments = load_chunks(input_path)

    if not segments:
        raise ValueError("Transcript is empty.")

    print(f"\nOriginal segments: {len(segments)}")

    print(
        f"Transcript duration: "
        f"{segments[0]['metadata']['duration']:.2f}s"
    )

    # Step 2: Group transcript segments
    start = perf_counter()

    groups = group_transcript_segments(
        segments,
        max_chars=1000,
        max_duration=60.0,
        max_gap=10.0,
        overlap_segments=1
    )

    grouping_time = perf_counter() - start

    print(f"\nTotal groups: {len(groups)}")

    print(
        f"Grouping time: {grouping_time:.4f}s"
    )

    # Step 3: Generate final chunks
    start = perf_counter()

    chunks = create_chunks(
        groups,
        chunk_size=1000,
        chunk_overlap=150
    )

    chunking_time = perf_counter() - start

    if not chunks:
        raise ValueError("No chunks generated.")

    lengths = [
        len(chunk["text"])
        for chunk in chunks
    ]

    reduction = (
        1 - len(chunks) / len(segments)
    ) * 100

    print("\n" + "=" * 65)
    print("CHUNK STATISTICS")
    print("=" * 65)

    print(f"Original segments: {len(segments)}")
    print(f"Transcript groups: {len(groups)}")
    print(f"Final chunks: {len(chunks)}")

    print(f"Minimum length: {min(lengths)}")
    print(f"Maximum length: {max(lengths)}")

    print(
        f"Average length: "
        f"{sum(lengths) / len(lengths):.2f}"
    )

    print(f"Record reduction: {reduction:.2f}%")

    print(f"Chunking time: {chunking_time:.4f}s")

    print(
        f"Total preprocessing time: "
        f"{grouping_time + chunking_time:.4f}s"
    )

    # Step 4: Verify segment coverage
    original_indices = {
        segment["metadata"]["segment_index"]
        for segment in segments
        if segment["text"].strip()
    }

    covered_indices = set()

    for chunk in chunks:

        covered_indices.update(
            chunk["metadata"]["segment_indices"]
        )

    assert original_indices == covered_indices

    print("\nSegment coverage: 100%")

    # Step 5: Validate chunk size
    assert all(
        0 < len(chunk["text"]) <= 1000
        for chunk in chunks
    )

    # Step 6: Validate metadata and timestamps
    for chunk in chunks:

        metadata = chunk["metadata"]

        assert metadata["source_type"] == "youtube"

        assert metadata["video_id"] == "wtDDjBOfTZo"

        assert metadata["language"] == "en"

        assert (
            0 <= metadata["start_time"]
            <= metadata["end_time"]
            <= metadata["duration"]
        )

        assert metadata["source_url"] == (
            "https://www.youtube.com/watch?v=wtDDjBOfTZo"
        )

    # Step 7: Verify unique chunk IDs
    chunk_ids = [
        chunk["metadata"]["chunk_id"]
        for chunk in chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids))

    # Step 8: Display first three chunks
    print("\n" + "=" * 65)
    print("FIRST 3 YOUTUBE CHUNKS")
    print("=" * 65)

    for index, chunk in enumerate(chunks[:3], 1):

        metadata = chunk["metadata"]

        print(f"\nChunk {index}")

        print(
            f"Timestamp: "
            f"{metadata['start_time']:.2f}s - "
            f"{metadata['end_time']:.2f}s"
        )

        print(
            f"Segments: {metadata['segment_count']}"
        )

        print(
            f"Characters: {len(chunk['text'])}"
        )

        print(f"\n{chunk['text']}")

        print("-" * 65)

    # Step 9: Save processed chunks
    output_path = (
        "data/processed/"
        "youtube_wtDDjBOfTZo_chunks.json"
    )

    save_chunks(chunks, output_path)

    print("\nAll validation checks passed.")


if __name__ == "__main__":

    main()