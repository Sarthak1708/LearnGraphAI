import json
from pathlib import Path
from collections import Counter
from datetime import datetime
from statistics import mean

from app.database.supabase_client import (
    get_supabase_client
)

from app.embeddings.embedding_model import (
    get_embedding_model
)

from app.llm.llm_model import get_llm

from app.rag.rag_pipeline import (
    generate_rag_answer
)

from app.utils.source_formatter import (
    format_citation
)


WORKSPACE_NAME = "Machine Learning"

TOP_K = 5

OUTPUT_PATH = Path(
    "data/processed/multisource_rag_results.json"
)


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


def display_response(response):

    print("\n" + "=" * 65)
    print("LEARNGRAPH AI RESPONSE")
    print("=" * 65)

    print("\nStatus:", response["status"])

    print("\nAnswer:\n")
    print(response["answer"])

    sources = response.get("sources", [])

    if sources:

        print("\n" + "-" * 65)
        print("CITED SOURCES")
        print("-" * 65)

        for source in sources:

            print(format_citation(source))

            score = source.get("similarity_score")

            if score is not None:

                print(f"    Similarity: {score:.4f}")

            print()

    source_distribution = Counter(
        source.get("source_type", "unknown")
        for source in sources
    )

    print("\n" + "-" * 65)
    print("PERFORMANCE METRICS")
    print("-" * 65)

    print(
        "Retrieved chunks:",
        response.get("retrieved_chunks", 0)
    )

    print("Cited sources:", len(sources))

    print(
        "Cited source types:",
        dict(source_distribution)
    )

    print(
        f"Retrieval time: "
        f"{response.get('retrieval_time', 0):.4f}s"
    )

    print(
        f"Generation time: "
        f"{response.get('generation_time', 0):.4f}s"
    )

    print(
        f"Total time: "
        f"{response.get('total_time', 0):.4f}s"
    )

    print(
        "Input tokens:",
        response.get("input_tokens", 0)
    )

    print(
        "Output tokens:",
        response.get("output_tokens", 0)
    )

    print(
        "Total tokens:",
        response.get("total_tokens", 0)
    )


def save_results(results):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )


def display_summary(results):

    if not results:
        return

    responses = [
        item["response"]
        for item in results
        if "response" in item
    ]

    status_counts = Counter(
        response["status"]
        for response in responses
    )

    print("\n" + "=" * 65)
    print("SESSION SUMMARY")
    print("=" * 65)

    print("Total questions:", len(results))

    print("Completed responses:", len(responses))

    print(
        "Execution errors:",
        len(results) - len(responses)
    )

    print("Response statuses:", dict(status_counts))

    if responses:

        print(
            f"Average retrieval time: "
            f"{mean(r.get('retrieval_time', 0) for r in responses):.4f}s"
        )

        print(
            f"Average generation time: "
            f"{mean(r.get('generation_time', 0) for r in responses):.4f}s"
        )

        print(
            f"Average total time: "
            f"{mean(r.get('total_time', 0) for r in responses):.4f}s"
        )

        print(
            "Total tokens consumed:",
            sum(
                r.get("total_tokens", 0)
                for r in responses
            )
        )

    print(f"\nResults saved to: {OUTPUT_PATH}")


def main():

    print("=" * 65)
    print("LEARNGRAPH AI - MULTI-SOURCE RAG")
    print("=" * 65)

    workspace_id = get_workspace_id()

    print(f"\nWorkspace: {WORKSPACE_NAME}")
    print(f"Workspace ID: {workspace_id}")

    print("\nLoading embedding model...")

    get_embedding_model()

    print("Initializing LLM client...")

    get_llm()

    print("\nSystem ready.")
    print("Type 'exit' to stop.")

    results = []

    while True:

        question = input(
            "\nEnter your question: "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:

            response = generate_rag_answer(
                question=question,
                workspace_id=workspace_id,
                top_k=TOP_K,
                debug=True
            )

            display_response(response)

            results.append({
                "question": question,
                "timestamp": datetime.now().isoformat(),
                "response": response
            })

        except Exception as error:

            print(
                f"\nError: "
                f"{type(error).__name__}"
            )

            print(str(error))

            results.append({
                "question": question,
                "timestamp": datetime.now().isoformat(),
                "error": str(error)
            })

        save_results(results)

    display_summary(results)


if __name__ == "__main__":

    main()