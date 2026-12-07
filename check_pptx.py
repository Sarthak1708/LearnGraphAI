from time import perf_counter

from app.ingestion.pptx_loader import load_pptx


def main():

    file_path = "data/uploads/sample_ml.pptx"

    print("=" * 60)
    print("LEARNGRAPH AI - POWERPOINT INGESTION")
    print("=" * 60)

    start_time = perf_counter()

    slides = load_pptx(file_path)

    elapsed_time = perf_counter() - start_time

    total_characters = sum(
        len(slide["text"])
        for slide in slides
    )

    print("\nEXTRACTION STATISTICS")

    print(f"Slides extracted: {len(slides)}")
    print(f"Total characters: {total_characters}")
    print(f"Extraction time: {elapsed_time:.4f} seconds")

    print("\nFIRST THREE EXTRACTED SLIDES")

    for slide in slides[:3]:

        metadata = slide["metadata"]

        print("\n" + "-" * 60)

        print(f"Source: {metadata['source']}")
        print(f"Source type: {metadata['source_type']}")
        print(f"Slide number: {metadata['slide_number']}")

        print("\nExtracted text:")

        print(slide["text"][:1000])


if __name__ == "__main__":
    main()