import numpy as np

from app.embeddings.embedding_model import get_embedding_model


def main():

    print("Loading BGE-small embedding model...")

    model = get_embedding_model()

    print("Model loaded successfully!")

    text = "PCA reduces the dimensionality of data."

    embedding = model.encode(
        text,
        normalize_embeddings=True
    )

    print("\nOriginal text:", text)
    print("\nEmbedding shape:", embedding.shape)
    print("\nFirst 10 values:", embedding[:10])
    print("\nData type:", embedding.dtype)
    print("\nVector norm:", np.linalg.norm(embedding))
    print("\nMaximum sequence length:", model.max_seq_length)
    print("\nModel caching verified:", model is get_embedding_model())


if __name__ == "__main__":
    main()