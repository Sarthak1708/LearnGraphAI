from app.ingestion.pdf_loader import load_pdf
from app.preprocessing.text_cleaner import clean_pages
from app.preprocessing.chunker import create_chunks
from app.utils.file_handler import save_chunks, load_chunks


def main():

    file_path = "data/uploads/PML_CME_Notes.pdf"

    # Step 1: Extract text
    pages = load_pdf(file_path)

    # Step 2: Clean text
    cleaned_pages = clean_pages(pages)

    # Step 3: Generate chunks
    chunks = create_chunks(
        cleaned_pages,
        chunk_size=1000,
        chunk_overlap=150
    )
    # Save processed chunks
    output_path = "data/processed/pml_chunks.json"

    save_chunks(chunks, output_path)

    # Verify that the saved file can be loaded
    loaded_chunks = load_chunks(output_path)

    print(f"Chunks loaded from JSON: {len(loaded_chunks)}")

    # Verify that no data was lost
    assert chunks == loaded_chunks, "JSON verification failed!"

    print("JSON verification successful!")
    

    # Display statistics
    print("=" * 60)
    print("LEARNGRAPH AI - INGESTION STATISTICS")
    print("=" * 60)

    print(f"Pages extracted: {len(pages)}")
    print(f"Pages cleaned: {len(cleaned_pages)}")
    print(f"Total chunks generated: {len(chunks)}")

    if not chunks:
        print("No chunks were generated.")
        return

    chunk_lengths = [
        len(chunk["text"]) for chunk in chunks
    ]

    print(f"Minimum chunk size: {min(chunk_lengths)}")
    print(f"Maximum chunk size: {max(chunk_lengths)}")
    print(
        f"Average chunk size: "
        f"{sum(chunk_lengths) / len(chunks):.2f}"
    )

    # Display the first three chunks
    for chunk in chunks[:3]:

        print("\n" + "=" * 60)

        print("METADATA:")
        print(chunk["metadata"])

        print("\nCHUNK CONTENT:")
        print(chunk["text"])


if __name__ == "__main__":
    main()