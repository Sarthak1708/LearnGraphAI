from collections import Counter
from time import perf_counter

from app.database.supabase_client import (
    get_supabase_client
)

from app.embeddings.embedding_model import (
    get_embedding_model
)

from app.retrieval.vector_search import (
    database_vector_search
)

from app.utils.source_formatter import (
    format_source_location,
    build_source_link
)


WORKSPACE_NAME = "Machine Learning"

TOP_K = 5


def get_workspace_id():

    client = get_supabase_client()

    response = (
        client.table("workspaces")
        .select("id")
        .eq("name", WORKSPACE_NAME)
        .limit(1)
        .execute()
    )

    if not response.data:

        raise ValueError("Workspace not found.")

    return response.data[0]["id"]


def main():

    print("=" * 65)
    print("LEARNGRAPH AI - MULTI-SOURCE RETRIEVAL")
    print("=" * 65)

    workspace_id = get_workspace_id()

    print(f"\nWorkspace: {WORKSPACE_NAME}")
    print(f"Workspace ID: {workspace_id}")

    # Preload embedding model
    start = perf_counter()

    get_embedding_model()

    print(
        f"Model load time: "
        f"{perf_counter() - start:.4f}s"
    )

    print(f"Top-K: {TOP_K}")

    print("\nType 'exit' to stop.")

    while True:

        question = input("\nEnter query: ").strip()

        if question.lower() == "exit":

            break

        if not question:

            continue

        try:

            start = perf_counter()

            results = database_vector_search(
                query=question,
                workspace_id=workspace_id,
                top_k=TOP_K
            )

            elapsed = perf_counter() - start

            if not results:

                print("No results found.")

                continue

            source_distribution = Counter()

            print("\n" + "=" * 65)
            print("RETRIEVAL RESULTS")
            print("=" * 65)

            for rank, result in enumerate(
                results, start=1
            ):

                metadata = result["metadata"]

                source_type = metadata.get(
                    "source_type", "unknown"
                )

                source_distribution[source_type] += 1

                location = format_source_location(
                    metadata
                )

                source_link = build_source_link(
                    metadata
                )

                print(f"\nRank: {rank}")

                print(
                    f"Similarity: "
                    f"{result['similarity_score']:.4f}"
                )

                print(
                    f"Source type: "
                    f"{source_type.upper()}"
                )

                print(
                    f"Source: {metadata['source']}"
                )

                print(f"Location: {location}")

                if source_link:

                    print(f"Source link: {source_link}")

                print(
                    f"\nContent:\n"
                    f"{result['text'][:600]}"
                )

                print("-" * 65)

            print("\nRETRIEVAL SUMMARY")

            print(f"Results returned: {len(results)}")

            print(
                f"Unique source types: "
                f"{len(source_distribution)}"
            )

            print(
                f"Unique documents: "
                f"{len({r['metadata']['document_id'] for r in results})}"
            )

            print(
                f"Source distribution: "
                f"{dict(source_distribution)}"
            )

            print(
                f"Highest similarity: "
                f"{results[0]['similarity_score']:.4f}"
            )

            print(
                f"Retrieval time: {elapsed:.4f}s"
            )

        except Exception as error:

            print(f"Error: {type(error).__name__}")

            print(str(error))


if __name__ == "__main__":

    main()