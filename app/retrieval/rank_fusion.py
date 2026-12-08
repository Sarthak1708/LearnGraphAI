
def reciprocal_rank_fusion(
    dense_results: list[dict],
    keyword_results: list[dict],
    k: int = 60,
    top_k: int = 20
) -> list[dict]:

    if k <= 0:
        raise ValueError("k must be positive.")

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    fused_results = {}

    ranked_lists = [
        ("dense", dense_results),
        ("keyword", keyword_results)
    ]

    for method, results in ranked_lists:

        seen_ids = set()

        for rank, result in enumerate(results, start=1):

            chunk_id = result["metadata"]["chunk_id"]

            if chunk_id in seen_ids:
                continue

            seen_ids.add(chunk_id)

            if chunk_id not in fused_results:

                fused_results[chunk_id] = {
                    "text": result["text"],
                    "metadata": dict(result["metadata"]),
                    "similarity_score": None,
                    "keyword_score": None,
                    "dense_rank": None,
                    "keyword_rank": None,
                    "rrf_score": 0.0
                }

            chunk = fused_results[chunk_id]

            chunk["rrf_score"] += 1 / (k + rank)

            if method == "dense":

                chunk["dense_rank"] = rank

                chunk["similarity_score"] = result[
                    "similarity_score"
                ]

            else:

                chunk["keyword_rank"] = rank

                chunk["keyword_score"] = result[
                    "keyword_score"
                ]

    sorted_results = sorted(
        fused_results.values(),
        key=lambda item: (
            -item["rrf_score"],
            item["metadata"]["chunk_id"]
        )
    )

    return sorted_results[:top_k]
