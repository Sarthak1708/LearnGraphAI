from time import perf_counter

from app.ingestion.youtube_loader import load_youtube

from app.utils.file_handler import save_chunks


def main():

    print("=" * 65)
    print("LEARNGRAPH AI - YOUTUBE TRANSCRIPT EXTRACTION")
    print("=" * 65)

    url = input("\nEnter YouTube URL: ").strip()

    try:

        start = perf_counter()

        documents = load_youtube(url)

        elapsed = perf_counter() - start

        metadata = documents[0]["metadata"]

        total_characters = sum(
            len(doc["text"])
            for doc in documents
        )

        total_words = sum(
            len(doc["text"].split())
            for doc in documents
        )

        duration = metadata["duration"]

        print("\n" + "=" * 65)
        print("TRANSCRIPT STATISTICS")
        print("=" * 65)

        print(f"Video ID: {metadata['video_id']}")
        print(f"Source URL: {metadata['source_url']}")
        print(f"Language: {metadata['language']}")
        print(f"Generated captions: {metadata['is_generated']}")
        print(f"Transcript duration: {duration:.2f}s")
        print(f"Total segments: {len(documents)}")
        print(f"Total characters: {total_characters}")
        print(f"Total words: {total_words}")
        print(f"Extraction time: {elapsed:.4f}s")

        if elapsed > 0:

            print(
                f"Extraction speed: "
                f"{duration / elapsed:.2f}x"
            )

        print("\nFIRST 5 TRANSCRIPT SEGMENTS")
        print("-" * 65)

        for document in documents[:5]:

            metadata = document["metadata"]

            print(
                f"\n[{metadata['start_time']:.2f}s"
                f" - {metadata['end_time']:.2f}s]"
            )

            print(document["text"])

        # Validate transcript output
        assert len(documents) > 0

        assert all(
            doc["text"].strip()
            for doc in documents
        )

        assert all(
            doc["metadata"]["source_type"] == "youtube"
            for doc in documents
        )

        assert all(
            0 <= doc["metadata"]["start_time"]
            <= doc["metadata"]["end_time"]
            <= duration
            for doc in documents
        )

        video_id = documents[0]["metadata"]["video_id"]

        output_path = (
            f"data/processed/"
            f"youtube_{video_id}_transcript.json"
        )

        save_chunks(documents, output_path)

        print("\nAll validation checks passed.")

    except Exception as error:

        print(f"\nError type: {type(error).__name__}")

        print(f"Error message: {error}")


if __name__ == "__main__":

    main()