
import json
import random

from pathlib import Path

from app.database.supabase_client import get_supabase_client
from app.embeddings.embedding_model import get_embedding_model
from app.retrieval.reranker_model import get_reranker_model
from app.retrieval.retrieval_manager import retrieve_documents
from app.utils.source_formatter import format_source_location


WORKSPACE_NAME = "Machine Learning"

OUTPUT_PATH = Path(
    "data/processed/retrieval_eval_dataset.json"
)

QUESTIONS = [
    "What is Principal Component Analysis?",

    "How can we reduce the number of features "
    "in a dataset?",

    "How does learning rate affect gradient descent?",

    "What is the difference between bagging and boosting?",

    "How does L2 regularization prevent overfitting?",

    "What is the difference between overfitting "
    "and underfitting?",

    "Explain the different types of machine learning.",

    "Why should I avoid using my company email for Claude?"
]

MODES = ["dense", "hybrid", "advanced"]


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


def save_dataset(dataset):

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
            dataset,
            file,
            indent=4,
            ensure_ascii=False
        )


def main():

    workspace_id = get_workspace_id()

    print("Loading models...")

    get_embedding_model()
    get_reranker_model()

    dataset = []

    if OUTPUT_PATH.exists():

        with open(
            OUTPUT_PATH,
            encoding="utf-8"
        ) as file:

            dataset = json.load(file)

    completed_ids = {
        item["question_id"]
        for item in dataset
    }

    for index, question in enumerate(
        QUESTIONS,
        start=1
    ):

        question_id = f"Q{index}"

        if question_id in completed_ids:
            continue

        print("\n" + "=" * 60)
        print(f"{question_id}: {question}")
        print("=" * 60)

        candidates = {}

        # Collect results from all retrieval methods

        for mode in MODES:

            results = retrieve_documents(
                query=question,
                workspace_id=workspace_id,
                top_k=5,
                mode=mode
            )

            for result in results:

                chunk_id = result["metadata"]["chunk_id"]

                candidates[chunk_id] = result

        # Hide retrieval rankings during judgment

        chunks = list(candidates.values())

        random.Random(42 + index).shuffle(chunks)

        relevant_ids = []
        judged_ids = []

        for rank, chunk in enumerate(
            chunks,
            start=1
        ):

            metadata = chunk["metadata"]

            print("\n" + "-" * 60)

            print(f"Candidate {rank}/{len(chunks)}")

            print(f"Question: {question}")

            print(f"Source: {metadata['source']}")

            print(
                f"Location: "
                f"{format_source_location(metadata)}"
            )

            print("\nCONTENT:\n")

            print(chunk["text"])

            while True:

                label = input(
                    "\nRelevant? (y/n/exit): "
                ).strip().lower()

                if label in {"y", "n", "exit"}:
                    break

            if label == "exit":

                print(
                    "Completed questions have been saved. "
                    "The current question will restart."
                )

                return

            judged_ids.append(
                metadata["chunk_id"]
            )

            if label == "y":

                relevant_ids.append(
                    metadata["chunk_id"]
                )

        dataset.append({
            "question_id": question_id,
            "question": question,
            "workspace_id": workspace_id,
            "relevant_chunk_ids": relevant_ids,
            "judged_chunk_ids": judged_ids,
            "candidate_count": len(chunks)
        })

        save_dataset(dataset)

        print(
            f"\nRelevant chunks: {len(relevant_ids)}"
        )

    print("\nEvaluation dataset completed.")

    print(f"Questions labeled: {len(dataset)}")

    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
