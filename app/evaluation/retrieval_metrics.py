
from math import log2


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int = 5
) -> float:

    if k <= 0:
        raise ValueError("k must be positive.")

    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    retrieved = set(retrieved_ids[:k])

    hits = retrieved.intersection(relevant)

    return len(hits) / len(relevant)


def reciprocal_rank_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int = 5
) -> float:

    if k <= 0:
        raise ValueError("k must be positive.")

    relevant = set(relevant_ids)

    for rank, chunk_id in enumerate(
        retrieved_ids[:k],
        start=1
    ):

        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int = 5
) -> float:

    if k <= 0:
        raise ValueError("k must be positive.")

    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    dcg = 0.0

    seen = set()

    for rank, chunk_id in enumerate(
        retrieved_ids[:k],
        start=1
    ):

        if chunk_id in relevant and chunk_id not in seen:

            dcg += 1.0 / log2(rank + 1)

        seen.add(chunk_id)

    ideal_count = min(len(relevant), k)

    idcg = sum(
        1.0 / log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg


def evaluate_retrieval(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int = 5
) -> dict:

    return {
        "recall": recall_at_k(
            retrieved_ids,
            relevant_ids,
            k
        ),

        "reciprocal_rank": reciprocal_rank_at_k(
            retrieved_ids,
            relevant_ids,
            k
        ),

        "ndcg": ndcg_at_k(
            retrieved_ids,
            relevant_ids,
            k
        )
    }
