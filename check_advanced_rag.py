
import json

from pathlib import Path
from datetime import datetime

from app.database.supabase_client import get_supabase_client
from app.embeddings.embedding_model import get_embedding_model
from app.retrieval.reranker_model import get_reranker_model
from app.llm.llm_model import get_llm
from app.rag.rag_pipeline import generate_rag_answer
from app.utils.source_formatter import format_citation


WORKSPACE_NAME = "Machine Learning"

OUTPUT_PATH = Path(
    "data/processed/advanced_rag_results.json"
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


def format_score(score):

    if score is None:
        return "N/A"

    return f"{score:.6f}"


def display_response(response):

    print("\n" + "=" * 60)

    print(
        f"Retrieval mode: "
        f"{response['retrieval_mode']}"
    )

    print(f"Status: {response['status']}")

    print("\nANSWER\n")
    print(response["answer"])

    print("\nCITED SOURCES")

    for source in response.get("sources", []):

        print("\n" + format_citation(source))

        print(
            "Dense score:",
            format_score(
                source.get("similarity_score")
            )
        )

        print(
            "Keyword score:",
            format_score(
                source.get("keyword_score")
            )
        )

        print(
            "RRF score:",
            format_score(
                source.get("rrf_score")
            )
        )

        print(
            "Reranker score:",
            format_score(
                source.get("reranker_score")
            )
        )

    print("\nPERFORMANCE")

    print(
        f"Retrieved chunks: "
        f"{response.get('retrieved_chunks', 0)}"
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
        f"Input tokens: "
        f"{response.get('input_tokens', 0)}"
    )

    print(
        f"Output tokens: "
        f"{response.get('output_tokens', 0)}"
    )

    print(
        f"Total tokens: "
        f"{response.get('total_tokens', 0)}"
    )


def save_results(results):

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False
        )


def main():

    workspace_id = get_workspace_id()

    print("Loading embedding model...")
    get_embedding_model()

    print("Loading reranker model...")
    get_reranker_model()

    print("Loading LLM...")
    get_llm()

    results = []

    mode = "advanced"

    print("=" * 60)
    print("LEARNGRAPH AI - ADVANCED RAG")
    print("=" * 60)

    print("Commands:")
    print("/dense    - Dense retrieval")
    print("/hybrid   - Hybrid retrieval")
    print("/advanced - Advanced retrieval")
    print("exit      - Close application")

    while True:

        question = input(
            f"\n[{mode}] Enter question: "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        if question in {
            "/dense",
            "/hybrid",
            "/advanced"
        }:

            mode = question[1:]

            print(
                f"Retrieval mode changed to: {mode}"
            )

            continue

        try:

            response = generate_rag_answer(
                question=question,
                workspace_id=workspace_id,
                top_k=5,
                debug=True,
                retrieval_mode=mode
            )

            display_response(response)

            results.append({
                "question": question,
                "retrieval_mode": mode,
                "timestamp": datetime.now().isoformat(),
                "response": response
            })

            save_results(results)

        except Exception as error:

            print(f"\nRAG execution failed: {error}")

            results.append({
                "question": question,
                "retrieval_mode": mode,
                "timestamp": datetime.now().isoformat(),
                "error": str(error)
            })

            save_results(results)

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
