from time import perf_counter

from app.database.supabase_client import get_supabase_client
from app.retrieval.keyword_search import database_keyword_search
from app.utils.source_formatter import format_source_location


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

    workspace_id = get_workspace_id()

    print("=" * 60)
    print("LEARNGRAPH AI - KEYWORD SEARCH")
    print("=" * 60)

    print(f"Workspace: {WORKSPACE_NAME}")
    print(f"Top K: {TOP_K}")

    while True:

        query = input("\nEnter your query (or exit): ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        try:

            start = perf_counter()

            results = database_keyword_search(
                query=query,
                workspace_id=workspace_id,
                top_k=TOP_K
            )

            elapsed = perf_counter() - start

            if not results:
                print("\nNo matching chunks found.")
                print(f"Search time: {elapsed:.4f} seconds")
                continue

            for rank, result in enumerate(results, start=1):

                metadata = result["metadata"]

                print("\n" + "-" * 60)

                print(f"Rank: {rank}")
                print(
                    f"Keyword score: "
                    f"{result['keyword_score']:.6f}"
                )

                print(f"Source: {metadata['source']}")
                print(f"Source type: {metadata['source_type']}")
                print(
                    f"Location: "
                    f"{format_source_location(metadata)}"
                )

                print("\nContent:")
                print(result["text"][:500])

            print("\n" + "=" * 60)
            print(f"Retrieved chunks: {len(results)}")
            print(f"Search time: {elapsed:.4f} seconds")

        except Exception as error:
            print(f"\nSearch failed: {error}")


if __name__ == "__main__":
    main()