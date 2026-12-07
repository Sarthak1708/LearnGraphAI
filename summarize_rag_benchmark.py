import json

from pathlib import Path
from collections import Counter
from statistics import mean


RESULTS_PATH = Path(
    "data/processed/multisource_rag_results.json"
)


def main():

    if not RESULTS_PATH.exists():
        raise FileNotFoundError(RESULTS_PATH)

    with RESULTS_PATH.open(
        encoding="utf-8"
    ) as file:

        results = json.load(file)

    responses = [
        item["response"]
        for item in results
        if "response" in item
    ]

    statuses = Counter(
        response["status"]
        for response in responses
    )

    source_types = Counter(
        source.get("source_type", "unknown")
        for response in responses
        for source in response.get("sources", [])
    )

    print("=" * 60)
    print("MULTI-SOURCE RAG BASELINE")
    print("=" * 60)

    print("Total queries:", len(results))
    print("Completed responses:", len(responses))
    print("Errors:", len(results) - len(responses))

    print("Response statuses:", dict(statuses))
    print("Cited source types:", dict(source_types))

    if responses:

        for metric in [
            "retrieval_time",
            "generation_time",
            "total_time"
        ]:

            values = [
                response[metric]
                for response in responses
                if metric in response
            ]

            if values:

                print(
                    f"Average {metric}: "
                    f"{mean(values):.4f}s"
                )

        for metric in [
            "input_tokens",
            "output_tokens",
            "total_tokens"
        ]:

            total = sum(
                response.get(metric, 0)
                for response in responses
            )

            print(f"Total {metric}: {total}")

    print("\nQUESTION-WISE STATUS")

    for index, item in enumerate(results, 1):

        status = item.get(
            "response", {}
        ).get("status", "error")

        print(
            f"{index}. {item['question']} "
            f"-> {status}"
        )


if __name__ == "__main__":

    main()