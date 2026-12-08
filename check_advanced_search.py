
from time import perf_counter

from app.database.supabase_client import get_supabase_client
from app.embeddings.embedding_model import get_embedding_model
from app.retrieval.reranker_model import get_reranker_model
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.reranker import rerank_results
from app.utils.source_formatter import format_source_location


WORKSPACE_NAME = "Machine Learning"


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

    print("Loading embedding model...")
    get_embedding_model()

    print("Loading reranking model...")
    get_reranker_model()

    print("=" * 60)
    print("LEARNGRAPH AI - ADVANCED RETRIEVAL")
    print("=" * 60)

    while True:

        query = input("\nEnter query (or exit): ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        try:

            start = perf_counter()

            hybrid_results = hybrid_search(
                query=query,
                workspace_id=workspace_id,
                dense_k=20,
                keyword_k=20,
                top_k=20
            )

            hybrid_time = perf_counter() - start

            print("\nBEFORE RERANKING")

            for rank, result in enumerate(
                hybrid_results[:5],
                start=1
            ):

                metadata = result["metadata"]

                print(
                    f"{rank}. {metadata['source']} | "
                    f"{format_source_location(metadata)} | "
                    f"RRF: {result['rrf_score']:.6f}"
                )

            start = perf_counter()

            final_results = rerank_results(
                query=query,
                results=hybrid_results,
                top_k=5
            )

            reranking_time = perf_counter() - start

            print("\nAFTER RERANKING")

            for result in final_results:

                metadata = result["metadata"]

                print("\n" + "-" * 60)

                print(
                    f"Original rank: {result['original_rank']}"
                )

                print(
                    f"Reranked rank: {result['reranked_rank']}"
                )

                print(
                    f"RRF score: {result['rrf_score']:.6f}"
                )

                print(
                    f"Reranker score: "
                    f"{result['reranker_score']:.6f}"
                )

                print(f"Source: {metadata['source']}")

                print(
                    f"Location: "
                    f"{format_source_location(metadata)}"
                )

                print("\nContent:")
                print(result["text"][:400])

            print("\n" + "=" * 60)

            print(f"Hybrid candidates: {len(hybrid_results)}")

            print(f"Final candidates: {len(final_results)}")

            print(f"Hybrid time: {hybrid_time:.4f} seconds")

            print(
                f"Reranking time: {reranking_time:.4f} seconds"
            )

            print(
                f"Total retrieval time: "
                f"{hybrid_time + reranking_time:.4f} seconds"
            )

        except Exception as error:

            print(f"Search failed: {error}")


if __name__ == "__main__":
    main()
