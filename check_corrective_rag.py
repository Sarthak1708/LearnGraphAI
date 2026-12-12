
from time import perf_counter

from app.agents.state import create_initial_state
from app.agents.graph import build_agent_graph

from app.embeddings.embedding_model import (
    get_embedding_model
)

from app.retrieval.reranker_model import (
    get_reranker_model
)

from check_agent_retrieval import (
    get_workspace_id,
    display_result,
    WORKSPACE_NAME
)


def main():

    print("Loading workspace...")

    workspace_id = get_workspace_id()

    print("Loading embedding model...")
    get_embedding_model()

    print("Loading reranker model...")
    get_reranker_model()

    graph = build_agent_graph()

    print("\n" + "=" * 60)
    print("LEARNGRAPH AI - CORRECTIVE AGENTIC RAG")
    print("=" * 60)

    print("Workspace:", WORKSPACE_NAME)
    print("Maximum corrective attempts: 1")
    print("Type 'exit' to stop.")

    while True:

        question = input(
            "\nEnter request: "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        initial_state = create_initial_state(
            question=question,
            workspace_id=workspace_id,
            retrieval_mode="advanced",
            top_k=5
        )

        start = perf_counter()

        result = graph.invoke(initial_state)

        elapsed = perf_counter() - start

        display_result(result, elapsed)

        print("\nCORRECTIVE RETRIEVAL SUMMARY")

        print(
            "Original question:",
            result["question"]
        )

        print(
            "Final search query:",
            result["search_query"]
        )

        print(
            "Corrective attempts:",
            result["retry_count"]
        )

        print(
            "Maximum retries:",
            result["max_retries"]
        )

        retrieval_attempts = sum(
            node in {"retrieve", "retrieve_failed"}
            for node in result["execution_trace"]
        )

        print(
            "Retrieval attempts:",
            retrieval_attempts
        )

        print(
            "Final status:",
            result["status"]
        )

        print("=" * 60)


if __name__ == "__main__":
    main()
