import numpy as np

from app.embeddings.embedding_model import get_embedding_model


QUERY_INSTRUCTION = (
    "Represent this sentence for searching relevant passages: "
)


def embed_query(query: str) -> np.ndarray:

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    model = get_embedding_model()

    formatted_query = QUERY_INSTRUCTION + query.strip()

    token_count = len(model.tokenizer.encode(
        formatted_query,
        add_special_tokens=True,
        truncation=False
    ))

    if token_count > model.max_seq_length:
        raise ValueError("Query exceeds the model token limit.")

    query_embedding = model.encode(
        formatted_query,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    return query_embedding


def semantic_search(
    query: str,
    embeddings: np.ndarray,
    chunks: list[dict],
    top_k: int = 5
) -> list[dict]:

    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if embeddings.shape != (len(chunks), 384):
        raise ValueError("Invalid embedding matrix shape.")

    if not chunks:
        raise ValueError("No document chunks available.")

    # Generate query embedding
    query_embedding = embed_query(query)

    # Calculate cosine similarity
    similarity_scores = embeddings @ query_embedding

    # Rank chunks by similarity
    top_indices = np.argsort(
        similarity_scores
    )[::-1][:top_k]

    results = []

    for index in top_indices:

        results.append({
            "text": chunks[index]["text"],
            "metadata": chunks[index]["metadata"].copy(),
            "similarity_score": float(
                similarity_scores[index]
            )
        })

    return results