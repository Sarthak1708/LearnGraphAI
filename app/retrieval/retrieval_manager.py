
from app.retrieval.vector_search import database_vector_search
from app.retrieval.hybrid_search import hybrid_search
from app.retrieval.advanced_search import advanced_search


SUPPORTED_MODES = {"dense", "hybrid", "advanced"}


def retrieve_documents(
    query: str,
    workspace_id: str,
    top_k: int = 5,
    mode: str = "advanced"
) -> list[dict]:

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    if mode not in SUPPORTED_MODES:
        raise ValueError(
            f"Unsupported retrieval mode: {mode}"
        )

    if not 1 <= top_k <= 100:
        raise ValueError(
            "top_k must be between 1 and 100."
        )

    candidate_k = max(20, top_k)

    if mode == "dense":

        return database_vector_search(
            query=query,
            workspace_id=workspace_id,
            top_k=top_k
        )

    if mode == "hybrid":

        return hybrid_search(
            query=query,
            workspace_id=workspace_id,
            dense_k=candidate_k,
            keyword_k=candidate_k,
            top_k=top_k,
            rrf_k=60
        )

    return advanced_search(
        query=query,
        workspace_id=workspace_id,
        dense_k=candidate_k,
        keyword_k=candidate_k,
        fusion_k=candidate_k,
        top_k=top_k,
        rrf_k=60
    )
