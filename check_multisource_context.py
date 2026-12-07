import json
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

from app.rag.context_builder import (
    build_context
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
    print("LEARNGRAPH AI - MULTI-SOURCE CONTEXT")
    print("=" * 65)

    workspace_id = get_workspace_id()

    get_embedding_model()

    while True:

        question = input(
            "\nEnter question: "
        ).strip()

        if question.lower() == "exit":

            break

        if not question:

            continue

        start = perf_counter()

        results = database_vector_search(
            query=question,
            workspace_id=workspace_id,
            top_k=TOP_K
        )

        retrieval_time = perf_counter() - start

        start = perf_counter()

        context, sources = build_context(
            results
        )

        context_time = perf_counter() - start

        print("\n" + "=" * 65)
        print("GENERATED LLM CONTEXT")
        print("=" * 65)

        print(context)

        print("\n" + "=" * 65)
        print("STRUCTURED SOURCE METADATA")
        print("=" * 65)

        print(
            json.dumps(
                sources,
                indent=4,
                ensure_ascii=False
            )
        )

        # Validate source mapping
        assert len(results) == len(sources)

        assert len({
            source["source_id"]
            for source in sources
        }) == len(sources)

        for result, source in zip(
            results,
            sources
        ):

            assert (
                f"[{source['source_id']}]"
                in context
            )

            assert (
                source["chunk_id"]
                == result["metadata"]["chunk_id"]
            )

            assert (
                source["source_type"]
                == result["metadata"]["source_type"]
            )

            assert (
                source["location"]
                != "Location unavailable"
            )

            if source["source_type"] == "youtube":

                assert source["source_url"]

        print("\n" + "=" * 65)
        print("CONTEXT SUMMARY")
        print("=" * 65)

        print(f"Retrieved chunks: {len(results)}")

        print(f"Source references: {len(sources)}")

        print(f"Context characters: {len(context)}")

        print(f"Context words: {len(context.split())}")

        print(
            f"Retrieval time: "
            f"{retrieval_time:.4f}s"
        )

        print(
            f"Context building time: "
            f"{context_time:.6f}s"
        )

        print("\nAll context validations passed.")


if __name__ == "__main__":

    main()