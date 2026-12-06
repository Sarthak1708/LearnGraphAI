import numpy as np

from app.utils.file_handler import load_chunks, save_chunks
from app.embeddings.embedding_generator import generate_embeddings


def main():

    input_path = "data/processed/pml_chunks.json"

    chunks = load_chunks(input_path)

    print("=" * 60)
    print("LEARNGRAPH AI - DOCUMENT VECTORIZATION")
    print("=" * 60)

    embeddings = generate_embeddings(
        chunks,
        batch_size=8
    )

    # Validate the generated embeddings
    assert embeddings.shape == (len(chunks), 384)
    assert np.isfinite(embeddings).all()

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0, atol=1e-5)

    print("\n" + "=" * 60)
    print("EMBEDDING STATISTICS")
    print("=" * 60)

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)
    print("Embedding dimensions:", embeddings.shape[1])
    print("Data type:", embeddings.dtype)
    print("Total numerical values:", embeddings.size)

    print(
        "Memory usage:",
        round(embeddings.nbytes / 1024, 2),
        "KiB"
    )

    print("Minimum vector norm:", norms.min())
    print("Maximum vector norm:", norms.max())

    # Save embeddings
    embedding_path = "data/processed/pml_embeddings.npy"

    np.save(embedding_path, embeddings)

    # Preserve corresponding text and metadata
    metadata_path = "data/processed/pml_embedding_metadata.json"

    save_chunks(chunks, metadata_path)

    # Verify saved embeddings
    loaded_embeddings = np.load(
        embedding_path,
        allow_pickle=False
    )

    loaded_chunks = load_chunks(metadata_path)

    assert np.array_equal(embeddings, loaded_embeddings)
    assert chunks == loaded_chunks

    print("\nEmbeddings saved successfully!")
    print("Metadata saved successfully!")
    print("Storage verification successful!")


if __name__ == "__main__":
    main()