
import json

from pathlib import Path
from statistics import mean
from time import perf_counter

from app.embeddings.embedding_model import get_embedding_model
from app.retrieval.reranker_model import get_reranker_model
from app.retrieval.retrieval_manager import retrieve_documents

from app.evaluation.retrieval_metrics import (
    evaluate_retrieval
)


DATASET_PATH = Path(
    "data/processed/retrieval_eval_dataset.json"
)

OUTPUT_PATH = Path(
    "data/processed/retrieval_benchmark.json"
)

MODES = ["dense", "hybrid", "advanced"]

TOP_K = 5


def load_dataset():

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            "Run prepare_evaluation_dataset.py first."
        )

    with open(
        DATASET_PATH,
        encoding="utf-8"
    ) as file:

        dataset = json.load(file)

    if not dataset:
        raise ValueError("Evaluation dataset is empty.")

    return dataset


def benchmark():

    dataset = load_dataset()

    print("Loading embedding model...")
    get_embedding_model()

    print("Loading reranking model...")
    get_reranker_model()

    # Warm up all retrieval methods

    first = dataset[0]

    print("Warming up retrieval methods...")

    for mode in MODES:

        retrieve_documents(
            query=first["question"],
            workspace_id=first["workspace_id"],
            top_k=TOP_K,
            mode=mode
        )

    results = {
        mode: []
        for mode in MODES
    }

    skipped_questions = []

    for index, item in enumerate(dataset):

        question = item["question"]

        relevant_ids = item["relevant_chunk_ids"]

        if not relevant_ids:

            skipped_questions.append(
                item["question_id"]
            )

            continue

        judged_ids = set(
            item["judged_chunk_ids"]
        )

        print("\n" + "=" * 60)

        print(f"Question: {question}")

        # Rotate execution order to reduce order bias

        offset = index % len(MODES)

        ordered_modes = (
            MODES[offset:] + MODES[:offset]
        )

        for mode in ordered_modes:

            start = perf_counter()

            retrieved = retrieve_documents(
                query=question,
                workspace_id=item["workspace_id"],
                top_k=TOP_K,
                mode=mode
            )

            latency = perf_counter() - start

            retrieved_ids = [
                chunk["metadata"]["chunk_id"]
                for chunk in retrieved
            ]

            unjudged_ids = [
                chunk_id
                for chunk_id in retrieved_ids
                if chunk_id not in judged_ids
            ]

            metrics = evaluate_retrieval(
                retrieved_ids,
                relevant_ids,
                TOP_K
            )

            record = {
                "question_id": item["question_id"],
                "question": question,
                "retrieved_chunk_ids": retrieved_ids,
                "unjudged_chunk_ids": unjudged_ids,
                "recall": metrics["recall"],
                "reciprocal_rank": metrics[
                    "reciprocal_rank"
                ],
                "ndcg": metrics["ndcg"],
                "latency_seconds": latency
            }

            results[mode].append(record)

            print(
                f"{mode.upper():10} | "
                f"Recall: {metrics['recall']:.4f} | "
                f"RR: {metrics['reciprocal_rank']:.4f} | "
                f"NDCG: {metrics['ndcg']:.4f} | "
                f"Time: {latency:.4f}s"
            )

            if unjudged_ids:

                print(
                    f"Warning: {len(unjudged_ids)} "
                    "unjudged chunks retrieved."
                )

    summary = {}

    for mode, records in results.items():

        if not records:
            raise ValueError(
                "No questions with known relevant chunks."
            )

        summary[mode] = {
            "questions": len(records),

            "recall_at_5": mean(
                r["recall"] for r in records
            ),

            "mrr_at_5": mean(
                r["reciprocal_rank"]
                for r in records
            ),

            "ndcg_at_5": mean(
                r["ndcg"] for r in records
            ),

            "average_latency_seconds": mean(
                r["latency_seconds"]
                for r in records
            ),

            "unjudged_results": sum(
                len(r["unjudged_chunk_ids"])
                for r in records
            )
        }

    print("\n" + "=" * 80)
    print("LEARNGRAPH AI - RETRIEVAL BENCHMARK")
    print("=" * 80)

    print(
        f"{'Mode':<12}"
        f"{'Recall@5':<12}"
        f"{'MRR@5':<12}"
        f"{'NDCG@5':<12}"
        f"{'Latency(s)':<12}"
    )

    print("-" * 80)

    for mode, metrics in summary.items():

        print(
            f"{mode:<12}"
            f"{metrics['recall_at_5']:<12.4f}"
            f"{metrics['mrr_at_5']:<12.4f}"
            f"{metrics['ndcg_at_5']:<12.4f}"
            f"{metrics['average_latency_seconds']:<12.4f}"
        )

    report = {
        "top_k": TOP_K,
        "dataset_size": len(dataset),
        "skipped_questions": skipped_questions,
        "summary": summary,
        "detailed_results": results
    }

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
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"\nBenchmark saved to: {OUTPUT_PATH}")

    print(f"Skipped questions: {skipped_questions}")

    if any(
        item["unjudged_results"] > 0
        for item in summary.values()
    ):

        print(
            "WARNING: Some results were not judged. "
            "Review them before reporting final metrics."
        )


if __name__ == "__main__":
    benchmark()
