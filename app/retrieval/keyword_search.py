from app.database.supabase_client import get_supabase_client


def database_keyword_search(
    query: str,
    workspace_id: str,
    top_k: int = 5
) -> list[dict]:

    query = query.strip()

    if not query:
        raise ValueError("Search query cannot be empty.")

    if not 1 <= top_k <= 100:
        raise ValueError("top_k must be between 1 and 100.")

    client = get_supabase_client()

    response = client.rpc(
        "search_document_keywords",
        {
            "search_query": query,
            "target_workspace_id": workspace_id,
            "match_count": top_k
        }
    ).execute()

    results = []

    for row in response.data:

        metadata = dict(row["metadata"] or {})

        metadata.update({
            "chunk_id": row["chunk_id"],
            "document_id": row["document_id"],
            "source": row["source"],
            "page_number": row["page_number"],
            "chunk_index": row["chunk_index"]
        })

        results.append({
            "text": row["content"],
            "metadata": metadata,
            "keyword_score": float(row["keyword_score"])
        })

    return results