
from time import perf_counter
from collections import Counter

from app.database.supabase_client import get_supabase_client
from app.embeddings.embedding_model import get_embedding_model
from app.retrieval.hybrid_search import hybrid_search
from app.utils.source_formatter import format_source_location


WORKSPACE_NAME = "Machine Learning"

DENSE_K = 20
KEYWORD_K = 20
TOP_K = 20
RRF_K = 60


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


def format_score(score):

    if score is None:
        return "N/A"

    return f"{score:.6f}"


def main():

    workspace_id = get_workspace_id()

    print("Loading embedding model...")
    get_embedding_model()

    print("=" * 60)
    print("LEARNGRAPH AI - HYBRID RETRIEVAL")
    print("=" * 60)

    print(f"Workspace: {WORKSPACE_NAME}")
    print(f"Dense candidates: {DENSE_K}")
    print(f"Keyword candidates: {KEYWORD_K}")
    print(f"Final candidates: {TOP_K}")
    print(f"RRF constant: {RRF_K}")

    while True:

        query = input("\nEnter your query (or exit): ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        try:

            start = perf_counter()

            results = hybrid_search(
                query=query,
                workspace_id=workspace_id,
                dense_k=DENSE_K,
                keyword_k=KEYWORD_K,
                top_k=TOP_K,
                rrf_k=RRF_K
            )

            elapsed = perf_counter() - start

            source_counts = Counter(
                result["metadata"]["source_type"]
                for result in results
            )

            both_methods = sum(
                result["dense_rank"] is not None
                and result["keyword_rank"] is not None
                for result in results
            )

            chunk_ids = [
                result["metadata"]["chunk_id"]
                for result in results
            ]

            assert len(chunk_ids) == len(set(chunk_ids))

            # Display only the first five results.
            for rank, result in enumerate(results[:5], start=1):

                metadata = result["metadata"]

                print("\n" + "-" * 60)

                print(f"Rank: {rank}")
                print(f"RRF score: {result['rrf_score']:.6f}")

                print(
                    "Dense score:",
                    format_score(result["similarity_score"])
                )

                print(
                    "Keyword score:",
                    format_score(result["keyword_score"])
                )

                print(f"Dense rank: {result['dense_rank']}")
                print(f"Keyword rank: {result['keyword_rank']}")

                print(f"Source: {metadata['source']}")
                print(f"Source type: {metadata['source_type']}")
                print(
                    f"Location: {format_source_location(metadata)}"
                )

                print("\nContent:")
                print(result["text"][:400])

            print("\n" + "=" * 60)
            print(f"Retrieved chunks: {len(results)}")
            print(f"Found by both methods: {both_methods}")
            print(f"Source distribution: {dict(source_counts)}")
            print(f"Duplicate chunks: 0")
            print(f"Search time: {elapsed:.4f} seconds")

        except Exception as error:

            print(f"\nSearch failed: {error}")


if __name__ == "__main__":
    main()
