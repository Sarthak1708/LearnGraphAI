
from time import perf_counter

from app.agents.state import create_initial_state
from app.agents.graph import build_agent_graph

from app.embeddings.embedding_model import (
    get_embedding_model
)

from app.retrieval.reranker_model import (
    get_reranker_model
)

from app.llm.llm_model import get_llm

from app.utils.source_formatter import format_citation

from check_agent_retrieval import (
    get_workspace_id,
    WORKSPACE_NAME
)


def display_agentic_result(result, elapsed):

    print("\n" + "=" * 60)
    print("LEARNGRAPH AI - AGENTIC RAG RESULT")
    print("=" * 60)

    print("Question:", result["question"])
    print("Intent:", result["intent"])
    print("Status:", result["status"])

    print(
        "Final search query:",
        result["search_query"]
    )

    print(
        "Retrieval mode:",
        result["retrieval_mode"]
    )

    print(
        "Context sufficient:",
        result["context_sufficient"]
    )

    print(
        "Corrective attempts:",
        result["retry_count"]
    )

    print("\nANSWER")
    print("-" * 60)

    print(result["answer"])

    print("\nSOURCES")
    print("-" * 60)

    if result["status"] == "success":

        for source in result["sources"]:
            print(format_citation(source))

    elif result["status"] == "ready_for_generation":

        print("Retrieved sources for future generation:")

        for source in result["sources"]:
            print(format_citation(source))

    else:

        print("No verified answer citations available.")

    print("\nPERFORMANCE")
    print("-" * 60)

    print(
        "Retrieved chunks:",
        len(result["retrieved_chunks"])
    )

    print(
        f"Retrieval time: "
        f"{result['retrieval_time']:.4f}s"
    )

    print(
        f"Generation time: "
        f"{result['generation_time']:.4f}s"
    )

    print(
        f"Total execution time: "
        f"{elapsed:.4f}s"
    )

    print("\nANSWER GENERATION TOKEN USAGE")
    print("-" * 60)

    print("Input tokens:", result["input_tokens"])
    print("Output tokens:", result["output_tokens"])
    print("Total tokens:", result["total_tokens"])

    print("\nEXECUTION TRACE")
    print("-" * 60)

    for index, node in enumerate(
        result["execution_trace"],
        start=1
    ):

        print(f"{index}. {node}")

    print("=" * 60)


def main():

    print("Loading workspace...")

    workspace_id = get_workspace_id()

    print("Loading embedding model...")
    get_embedding_model()

    print("Loading reranker model...")
    get_reranker_model()

    print("Initializing LLM...")
    get_llm()

    graph = build_agent_graph()

    print("\n" + "=" * 60)
    print("LEARNGRAPH AI - AGENTIC RAG")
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

        display_agentic_result(result, elapsed)


if __name__ == "__main__":
    main()
