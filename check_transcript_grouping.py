from app.utils.file_handler import (
    load_chunks,
    save_chunks
)

from app.preprocessing.transcript_grouper import (
    group_transcript_segments
)

from app.preprocessing.chunker import create_chunks


def main():

    segments = load_chunks(
        "data/processed/sample_lecture_transcript.json"
    )

    groups = group_transcript_segments(
        segments,
        max_chars=1000,
        max_duration=60,
        max_gap=10,
        overlap_segments=1
    )

    print("=" * 60)
    print("LEARNGRAPH AI - TRANSCRIPT GROUPING")
    print("=" * 60)

    print("\nGROUPING STATISTICS")

    print(f"Original segments: {len(segments)}")

    print(f"Grouped segments: {len(groups)}")

    reduction = (
        1 - len(groups) / len(segments)
    ) * 100

    print(f"Record reduction: {reduction:.2f}%")

    for group in groups:

        metadata = group["metadata"]

        print("\n" + "-" * 60)

        print(
            f"Group: {metadata['group_index']}"
        )

        print(
            f"Timestamp: "
            f"{metadata['start_time']}s - "
            f"{metadata['end_time']}s"
        )

        print(
            f"Segment count: "
            f"{metadata['segment_count']}"
        )

        print(
            f"Segment indices: "
            f"{metadata['segment_indices']}"
        )

        print(
            f"Characters: {len(group['text'])}"
        )

        print(f"\nText:\n{group['text']}")

    # Reuse our existing chunking pipeline
    chunks = create_chunks(
        groups,
        chunk_size=1000,
        chunk_overlap=150
    )

    print("\nFINAL CHUNK STATISTICS")

    print(f"Final chunks: {len(chunks)}")

    lengths = [
        len(chunk["text"])
        for chunk in chunks
    ]

    print(f"Minimum length: {min(lengths)}")

    print(f"Maximum length: {max(lengths)}")

    print(
        f"Average length: "
        f"{sum(lengths) / len(lengths):.2f}"
    )

    # Validate all original segments are preserved
    original_indices = {
        segment["metadata"]["segment_index"]
        for segment in segments
        if segment["text"].strip()
    }

    grouped_indices = {
        index
        for group in groups
        for index in group["metadata"]["segment_indices"]
    }

    assert original_indices == grouped_indices

    assert all(
        len(chunk["text"]) <= 1000
        for chunk in chunks
    )

    assert all(
        chunk["metadata"]["start_time"]
        <= chunk["metadata"]["end_time"]
        for chunk in chunks
    )

    save_chunks(
        chunks,
        "data/processed/sample_gradient_descent_chunks.json"
    )

    print("\nAll validation checks passed.")


if __name__ == "__main__":
    main()