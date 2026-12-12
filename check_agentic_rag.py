
from time import perf_counter

from app.agents.state import create_initial_state
from app.agents.graph import build_agent_graph

from app.embeddings.embedding_model import get_embedding_model
from app.retrieval.reranker_model import get_reranker_model

from app.llm.llm_model import get_llm

from check_agent_retrieval import (
    get_workspace_id,
    WORKSPACE_NAME,
    format_citation
)


def display_quiz(quiz: dict):

    print("\nQUIZ")
    print("=" * 60)

    print(quiz["title"])

    print(
        "Total questions:",
        len(quiz["questions"])
    )

    # Display questions and options

    for index, question in enumerate(
        quiz["questions"],
        start=1
    ):

        print(
            f"\nQ{index}. "
            f"{question['question']}"
        )

        for option_index, option in enumerate(
            question["options"]
        ):

            label = chr(65 + option_index)

            print(f"  {label}. {option}")

    # Display answer key and explanations

    print("\nANSWER KEY")
    print("=" * 60)

    for index, question in enumerate(
        quiz["questions"],
        start=1
    ):

        correct_index = question["correct_answer"]

        correct_label = chr(
            65 + correct_index
        )

        print(f"\nQ{index}. {correct_label}")

        print(
            "Correct answer:",
            question["options"][correct_index]
        )

        print(
            "Explanation:",
            question["explanation"]
        )

        print(
            "Sources:",
            ", ".join(question["source_ids"])
        )


def display_agentic_result(
    result: dict,
    elapsed: float
):

    print("\n" + "=" * 60)

    print("AGENTIC RAG RESULT")

    print("=" * 60)

    print("\nQuestion:", result["question"])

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

    # Display generated answer or notes

    print("\nANSWER")
    print("-" * 60)

    print(result["answer"])

    # Display structured quiz if available

    if result.get("quiz"):

        display_quiz(result["quiz"])

    # Display verified source references

    print("\nSOURCES")
    print("-" * 60)

    if (
        result["status"] == "success"
        and result["sources"]
    ):

        for source in result["sources"]:

            print(format_citation(source))

    else:

        print("No verified citations available.")

    # Display performance metrics

    print("\nPERFORMANCE")
    print("-" * 60)

    print(
        "Retrieved chunks:",
        len(result["retrieved_chunks"])
    )

    print(
        f"Retrieval time: "
        f"{result['retrieval_time']:.4f} seconds"
    )

    print(
        f"Generation time: "
        f"{result['generation_time']:.4f} seconds"
    )

    print(
        f"Total execution time: "
        f"{elapsed:.4f} seconds"
    )

    # Display token usage

    print("\nFINAL GENERATION TOKEN USAGE")
    print("-" * 60)

    print(
        "Input tokens:",
        result["input_tokens"]
    )

    print(
        "Output tokens:",
        result["output_tokens"]
    )

    print(
        "Total tokens:",
        result["total_tokens"]
    )

    # Display execution trace

    print("\nEXECUTION TRACE")
    print("-" * 60)

    for index, step in enumerate(
        result["execution_trace"],
        start=1
    ):

        print(f"{index}. {step}")

    print("\n" + "=" * 60)


def main():

    print("=" * 60)

    print("LEARNGRAPH AI - AGENTIC RAG")

    print("=" * 60)

    print("\nWorkspace:", WORKSPACE_NAME)

    print("\nLoading workspace...")

    workspace_id = get_workspace_id()

    print("Workspace ID:", workspace_id)

    # Preload models

    print("\nLoading embedding model...")

    get_embedding_model()

    print("\nLoading reranker model...")

    get_reranker_model()

    print("\nInitializing LLM...")

    get_llm()

    # Build LangGraph workflow

    print("\nBuilding Agentic RAG graph...")

    graph = build_agent_graph()

    print("\nSystem is ready.")

    print("\nSupported requests:")

    print("1. Ask a question")

    print("2. Generate study notes")

    print("3. Generate MCQs")

    print("\nType 'exit' to stop.")

    while True:

        question = input(
            "\nEnter your request: "
        ).strip()

        if question.lower() == "exit":

            print("\nExiting LearnGraph AI.")

            break

        if not question:

            print("Please enter a valid request.")

            continue

        try:

            initial_state = create_initial_state(
                question=question,
                workspace_id=workspace_id,
                retrieval_mode="advanced",
                top_k=5
            )

            start = perf_counter()

            result = graph.invoke(
                initial_state
            )

            elapsed = perf_counter() - start

            display_agentic_result(
                result,
                elapsed
            )

        except Exception as e:

            print("\nEXECUTION ERROR")

            print("Error type:", type(e).__name__)

            print("Error:", str(e))


if __name__ == "__main__":

    main()
