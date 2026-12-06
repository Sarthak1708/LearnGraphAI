from time import perf_counter

from app.database.supabase_client import get_supabase_client

from app.embeddings.embedding_model import get_embedding_model

from app.retrieval.vector_search import database_vector_search


def main():

    print("=" * 60)
    print("LEARNGRAPH AI - DATABASE VECTOR SEARCH")
    print("=" * 60)

    client = get_supabase_client()

    response = (
        client.table("workspaces")
        .select("id, name")
        .eq("name", "Machine Learning")
        .limit(1)
        .execute()
    )

    if not response.data:
        raise RuntimeError("Workspace not found.")

    workspace = response.data[0]

    workspace_id = workspace["id"]

    print("Workspace:", workspace["name"])
    print("Workspace ID:", workspace_id)

    print("\nLoading embedding model...")

    get_embedding_model()

    print("Model ready!")

    while True:

        query = input(
            "\nEnter your question (or exit): "
        )

        if query.strip().lower() == "exit":
            print("Search session ended.")
            break

        if not query.strip():
            print("Please enter a valid question.")
            continue

        start_time = perf_counter()

        try:

            results = database_vector_search(
                query=query,
                workspace_id=workspace_id,
                top_k=5
            )

        except Exception as error:

            print(
                f"Search failed: {type(error).__name__}"
            )

            print(error)
            continue

        elapsed_time = perf_counter() - start_time

        if not results:
            print("No chunks found.")
            continue

        print("\n" + "=" * 60)
        print("DATABASE SEARCH RESULTS")
        print("=" * 60)

        for rank, result in enumerate(
            results,
            start=1
        ):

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
            f"\nSearch time: "
            f"{elapsed_time:.4f} seconds"
        )


if __name__ == "__main__":
    main()