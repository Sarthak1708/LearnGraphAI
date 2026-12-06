from app.database.supabase_client import get_supabase_client

from app.retrieval.semantic_search import embed_query


def database_vector_search(
    query: str,
    workspace_id: str,
    top_k: int = 5
) -> list[dict]:

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if not 1 <= top_k <= 100:
        raise ValueError(
            "top_k must be between 1 and 100."
        )

    client = get_supabase_client()

    query_embedding = embed_query(query)

    response = client.rpc(
        "match_document_chunks",
        {
            "query_embedding": query_embedding.tolist(),
            "target_workspace_id": workspace_id,
            "match_count": top_k
        }
    ).execute()

    results = []

    for row in response.data:

        metadata = row["metadata"].copy()

        metadata["source"] = row["source"]
        metadata["page_number"] = row["page_number"]
        metadata["chunk_index"] = row["chunk_index"]
        metadata["chunk_id"] = row["chunk_id"]
        metadata["document_id"] = row["document_id"]

        results.append({
            "text": row["content"],
            "metadata": metadata,
            "similarity_score": float(row["similarity"])
        })

    return results