
from app.retrieval.vector_search import database_vector_search
from app.retrieval.keyword_search import database_keyword_search
from app.retrieval.rank_fusion import reciprocal_rank_fusion


def hybrid_search(
    query: str,
    workspace_id: str,
    dense_k: int = 20,
    keyword_k: int = 20,
    top_k: int = 20,
    rrf_k: int = 60
) -> list[dict]:

    query = query.strip()

    if not query:
        raise ValueError("Search query cannot be empty.")

    if not 1 <= dense_k <= 100:
        raise ValueError("dense_k must be between 1 and 100.")

    if not 1 <= keyword_k <= 100:
        raise ValueError("keyword_k must be between 1 and 100.")

    if not 1 <= top_k <= 100:
        raise ValueError("top_k must be between 1 and 100.")

    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive.")

    dense_results = database_vector_search(
        query=query,
        workspace_id=workspace_id,
        top_k=dense_k
    )

    keyword_results = database_keyword_search(
        query=query,
        workspace_id=workspace_id,
        top_k=keyword_k
    )

    fused_results = reciprocal_rank_fusion(
        dense_results=dense_results,
        keyword_results=keyword_results,
        k=rrf_k,
        top_k=top_k
    )

    return fused_results
