
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.reranker import rerank_results


def advanced_search(
    query: str,
    workspace_id: str,
    dense_k: int = 20,
    keyword_k: int = 20,
    fusion_k: int = 20,
    top_k: int = 5,
    rrf_k: int = 60
) -> list[dict]:

    if not 1 <= top_k <= fusion_k:
        raise ValueError(
            "top_k must be between 1 and fusion_k."
        )

    hybrid_results = hybrid_search(
        query=query,
        workspace_id=workspace_id,
        dense_k=dense_k,
        keyword_k=keyword_k,
        top_k=fusion_k,
        rrf_k=rrf_k
    )

    final_results = rerank_results(
        query=query,
        results=hybrid_results,
        top_k=top_k,
        batch_size=8
    )

    return final_results
