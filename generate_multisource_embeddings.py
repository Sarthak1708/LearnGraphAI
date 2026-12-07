from pathlib import Path
from time import perf_counter

import numpy as np

from app.embeddings.embedding_model import (
    get_embedding_model
)

from app.embeddings.embedding_generator import (
    generate_embeddings
)

from app.utils.file_handler import (
    load_chunks,
    save_chunks
)


PROCESSED_DIR = Path("data/processed")

EMBEDDING_DIMENSION = 384

BATCH_SIZE = 8


SOURCES = {
    "pptx": "unified_pptx_chunks.json",
    "audio": "unified_audio_chunks.json",
    "video": "unified_video_chunks.json",
    "youtube": "unified_youtube_chunks.json"
}


def main():

    print("=" * 65)
    print("LEARNGRAPH AI - MULTI-SOURCE EMBEDDINGS")
    print("=" * 65)

    # Load the embedding model once
    start = perf_counter()

    model = get_embedding_model()

    model_load_time = perf_counter() - start

    print(f"\nModel load time: {model_load_time:.4f}s")

    print(
        f"Embedding dimension: "
        f"{model.get_sentence_embedding_dimension()}"
    )

    print(f"Maximum tokens: {model.max_seq_length}")

    results = []

    total_start = perf_counter()

    for source_type, filename in SOURCES.items():

        print("\n" + "=" * 65)
        print(f"PROCESSING: {source_type.upper()}")
        print("=" * 65)

        input_path = PROCESSED_DIR / filename

        chunks = load_chunks(str(input_path))

        if not chunks:

            raise ValueError(
                f"No chunks found for {source_type}."
            )

        # Validate source metadata
        assert all(
            chunk["metadata"]["source_type"] == source_type
            for chunk in chunks
        )

        chunk_ids = [
            chunk["metadata"]["chunk_id"]
            for chunk in chunks
        ]

        assert len(chunk_ids) == len(set(chunk_ids))

        print(f"Loaded chunks: {len(chunks)}")

        # Generate embeddings
        start = perf_counter()

        embeddings = generate_embeddings(
            chunks,
            batch_size=BATCH_SIZE
        )

        elapsed = perf_counter() - start

        # Validate embedding shape
        expected_shape = (
            len(chunks),
            EMBEDDING_DIMENSION
        )

        assert embeddings.shape == expected_shape

        # Validate numerical values
        assert np.isfinite(embeddings).all()

        # Validate L2 normalization
        norms = np.linalg.norm(
            embeddings,
            axis=1
        )

        assert np.allclose(
            norms,
            1.0,
            atol=1e-5
        )

        # Define paired output files
        embedding_path = (
            PROCESSED_DIR /
            f"multisource_{source_type}_embeddings.npy"
        )

        metadata_path = (
            PROCESSED_DIR /
            f"multisource_{source_type}_metadata.json"
        )

        # Save embeddings
        np.save(
            embedding_path,
            embeddings
        )

        # Save corresponding chunk metadata
        save_chunks(
            chunks,
            str(metadata_path)
        )

        # Verify saved files
        loaded_embeddings = np.load(
            embedding_path,
            allow_pickle=False
        )

        loaded_metadata = load_chunks(
            str(metadata_path)
        )

        assert np.array_equal(
            embeddings,
            loaded_embeddings
        )

        assert chunks == loaded_metadata

        memory_kib = embeddings.nbytes / 1024

        print(f"\nEmbedding shape: {embeddings.shape}")
        print(f"Data type: {embeddings.dtype}")
        print(f"Minimum norm: {norms.min():.8f}")
        print(f"Maximum norm: {norms.max():.8f}")
        print(f"Vector memory: {memory_kib:.2f} KiB")
        print(f"Generation time: {elapsed:.4f}s")

        print(
            f"Chunks per second: "
            f"{len(chunks) / elapsed:.2f}"
        )

        print("All embedding validations passed.")

        results.append({
            "source_type": source_type,
            "chunks": len(chunks),
            "time": elapsed,
            "memory_kib": memory_kib
        })

    total_elapsed = perf_counter() - total_start

    print("\n" + "=" * 65)
    print("FINAL EMBEDDING SUMMARY")
    print("=" * 65)

    for result in results:

        print(
            f"{result['source_type']:10} | "
            f"Vectors: {result['chunks']:3} | "
            f"Time: {result['time']:.4f}s | "
            f"Memory: {result['memory_kib']:.2f} KiB"
        )

    total_vectors = sum(
        result["chunks"]
        for result in results
    )

    total_memory = sum(
        result["memory_kib"]
        for result in results
    )

    print(f"\nTotal new vectors: {total_vectors}")

    print(
        f"Total numerical values: "
        f"{total_vectors * EMBEDDING_DIMENSION}"
    )

    print(f"Total vector memory: {total_memory:.2f} KiB")

    print(f"Total execution time: {total_elapsed:.4f}s")

    print("\nAll source embeddings generated successfully.")


if __name__ == "__main__":

    main()