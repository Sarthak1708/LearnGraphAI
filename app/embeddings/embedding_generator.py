import numpy as np
from time import perf_counter

from app.embeddings.embedding_model import get_embedding_model


def generate_embeddings(
    chunks: list[dict],
    batch_size: int = 8
) -> np.ndarray:

    if not chunks:
        raise ValueError("No chunks available for embedding.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    model = get_embedding_model()

    texts = [chunk["text"] for chunk in chunks]

    print(f"Total chunks: {len(texts)}")
    print(f"Batch size: {batch_size}")

    # Check token lengths before embedding
    token_lengths = [
        len(model.tokenizer.encode(
            text,
            add_special_tokens=True,
            truncation=False
        ))
        for text in texts
    ]

    print(f"Minimum tokens: {min(token_lengths)}")
    print(f"Maximum tokens: {max(token_lengths)}")
    print(f"Average tokens: {np.mean(token_lengths):.2f}")

    oversized = [
        i for i, length in enumerate(token_lengths)
        if length > model.max_seq_length
    ]

    if oversized:
        raise ValueError(
            f"{len(oversized)} chunks exceed the token limit. "
            "Rechunk before generating embeddings."
        )

    print("\nGenerating embeddings...")

    start_time = perf_counter()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    elapsed_time = perf_counter() - start_time

    print(f"\nEmbedding time: {elapsed_time:.2f} seconds")
    print(f"Chunks per second: {len(texts) / elapsed_time:.2f}")

    return embeddings