from time import perf_counter

from app.ingestion.audio_loader import load_audio

from app.transcription.whisper_model import (
    get_whisper_model
)

from app.utils.file_handler import save_chunks


def main():

    file_path = "data/uploads/sample_gradient_descent.mp3"

    print("=" * 60)
    print("LEARNGRAPH AI - AUDIO TRANSCRIPTION")
    print("=" * 60)

    # Measure model initialization separately
    model_start = perf_counter()

    get_whisper_model()

    model_loading_time = perf_counter() - model_start

    print(
        f"\nModel loading time: "
        f"{model_loading_time:.4f} seconds"
    )

    # Measure complete transcription
    start_time = perf_counter()

    documents = load_audio(file_path)

    elapsed_time = perf_counter() - start_time

    duration = documents[0]["metadata"]["duration"]

    total_characters = sum(
        len(document["text"])
        for document in documents
    )

    total_words = sum(
        len(document["text"].split())
        for document in documents
    )

    real_time_factor = elapsed_time / duration

    print("\nTRANSCRIPTION STATISTICS")

    print(f"Audio duration: {duration:.2f} seconds")

    print(f"Segments extracted: {len(documents)}")

    print(f"Total characters: {total_characters}")

    print(f"Total words: {total_words}")

    print(
        f"Detected language: "
        f"{documents[0]['metadata']['language']}"
    )

    print(
        f"Transcription time: "
        f"{elapsed_time:.4f} seconds"
    )

    print(
        f"Real-time factor: "
        f"{real_time_factor:.4f}"
    )

    print(
        f"Processing speed: "
        f"{duration / elapsed_time:.2f}x real time"
    )

    print("\nFIRST FIVE TRANSCRIPT SEGMENTS")

    for document in documents[:5]:

        metadata = document["metadata"]

        print("\n" + "-" * 60)

        print(f"Source: {metadata['source']}")

        print(
            f"Timestamp: "
            f"{metadata['start_time']:.2f}s - "
            f"{metadata['end_time']:.2f}s"
        )

        print(f"Text: {document['text']}")

    # Validate metadata and timestamps
    for document in documents:

        metadata = document["metadata"]

        assert document["text"].strip()

        assert metadata["source_type"] == "audio"

        assert metadata["start_time"] >= 0

        assert (
            metadata["end_time"]
            >= metadata["start_time"]
        )

    save_chunks(
        documents,
        "data/processed/sample_lecture_transcript.json"
    )

    print("\nAll validation checks passed.")


if __name__ == "__main__":
    main()