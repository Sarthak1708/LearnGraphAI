import numpy as np
from time import perf_counter

from app.utils.file_handler import load_chunks
from app.embeddings.embedding_model import get_embedding_model
from app.retrieval.semantic_search import semantic_search


def main():

    embedding_path = "data/processed/pml_embeddings.npy"

    metadata_path = (
        "data/processed/pml_embedding_metadata.json"
    )

    embeddings = np.load(
        embedding_path,
        allow_pickle=False
    )

    chunks = load_chunks(metadata_path)

    print("=" * 60)
    print("LEARNGRAPH AI - SEMANTIC SEARCH")
    print("=" * 60)

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)

    print("\nLoading embedding model...")
    get_embedding_model()
    print("Model ready!")

    while True:

        query = input("\nEnter your question (or exit): ")

        if query.strip().lower() == "exit":
            print("Search session ended.")
            break

        if not query.strip():
            print("Please enter a valid question.")
            continue

        start_time = perf_counter()

        try:
            results = semantic_search(
                query=query,
                embeddings=embeddings,
                chunks=chunks,
                top_k=5
            )

        except ValueError as error:
            print(error)
            continue

        elapsed_time = perf_counter() - start_time

        print("\n" + "=" * 60)
        print("TOP 5 SEARCH RESULTS")
        print("=" * 60)

        for rank, result in enumerate(results, start=1):

            metadata = result["metadata"]

            print(f"\nRank: {rank}")

            print(
                f"Similarity: "
                f"{result['similarity_score']:.4f}"
            )

            print("Source:", metadata["source"])
            print("Page:", metadata["page_number"])

            print("\nText preview:")
            print(result["text"][:500])

            print("-" * 60)

        print(
            f"\nSearch time: {elapsed_time:.4f} seconds"
        )


if __name__ == "__main__":
    main()