
import numpy as np
import torch

from app.retrieval.reranker_model import get_reranker_model


def rerank_results(
    query: str,
    results: list[dict],
    top_k: int = 5,
    batch_size: int = 8
) -> list[dict]:

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if not results:
        return []

    model = get_reranker_model()

    pairs = [
        (query, result["text"])
        for result in results
    ]

    scores = model.predict(
        pairs,
        batch_size=batch_size,
        show_progress_bar=False,
        activation_fn=torch.nn.Identity(),
        convert_to_numpy=True
    )

    scores = np.asarray(scores)

    if scores.shape != (len(results),):
        raise ValueError("Unexpected reranker score shape.")

    if not np.isfinite(scores).all():
        raise ValueError("Invalid reranker scores.")

    reranked = []

    for rank, (result, score) in enumerate(
        zip(results, scores),
        start=1
    ):

        chunk = dict(result)

        chunk["metadata"] = dict(result["metadata"])

        chunk["original_rank"] = rank

        chunk["reranker_score"] = float(score)

        reranked.append(chunk)

    reranked.sort(
        key=lambda item: (
            -item["reranker_score"],
            item["original_rank"]
        )
    )

    final_results = reranked[:top_k]

    for rank, result in enumerate(final_results, start=1):

        result["reranked_rank"] = rank

    return final_results
