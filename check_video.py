from time import perf_counter

from app.ingestion.video_loader import load_video

from app.transcription.whisper_model import (
    get_whisper_model
)

from app.utils.file_handler import save_chunks


def main():

    file_path = "data/uploads/overfitting_vs_underfitting_sample.mp4"

    print("=" * 60)
    print("LEARNGRAPH AI - VIDEO INGESTION")
    print("=" * 60)

    # Load model separately for benchmarking
    model_start = perf_counter()

    get_whisper_model()

    model_time = perf_counter() - model_start

    print(f"Model loading time: {model_time:.4f}s")

    # Transcribe video
    start = perf_counter()

    documents = load_video(file_path)

    processing_time = perf_counter() - start

    # Calculate statistics
    duration = documents[0]["metadata"]["duration"]

    total_characters = sum(
        len(doc["text"])
        for doc in documents
    )

    total_words = sum(
        len(doc["text"].split())
        for doc in documents
    )

    rtf = processing_time / duration

    speed = duration / processing_time

    print("\nVIDEO TRANSCRIPTION STATISTICS")
    print("-" * 60)

    print(f"Source: {file_path}")
    print(f"Audio duration: {duration:.2f}s")
    print(f"Segments generated: {len(documents)}")
    print(f"Total characters: {total_characters}")
    print(f"Total words: {total_words}")

    print(
        f"Detected language: "
        f"{documents[0]['metadata']['language']}"
    )

    print(f"Processing time: {processing_time:.4f}s")
    print(f"Real-time factor: {rtf:.4f}")
    print(f"Processing speed: {speed:.2f}x")

    # Display first five segments
    print("\nFIRST FIVE TRANSCRIPT SEGMENTS")
    print("-" * 60)

    for document in documents[:5]:

        metadata = document["metadata"]

        print(
            f"\nSegment {metadata['segment_index']}"
        )

        print(
            f"Timestamp: "
            f"{metadata['start_time']:.2f}s - "
            f"{metadata['end_time']:.2f}s"
        )

        print(document["text"])

    # Validate output
    assert len(documents) > 0

    for document in documents:

        metadata = document["metadata"]

        assert document["text"].strip()

        assert metadata["source_type"] == "video"

        assert (
            0 <= metadata["start_time"]
            <= metadata["end_time"]
            <= metadata["duration"]
        )

    # Save transcript
    save_chunks(
        documents,
        "data/processed/sample_video_transcript.json"
    )

    print("\nAll validation checks passed.")


if __name__ == "__main__":
    main()