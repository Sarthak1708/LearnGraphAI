import numpy as np
import pytest

from app.retrieval import semantic_search as search


@pytest.fixture
def sample_data(monkeypatch):

    embeddings = np.zeros(
        (3, 384),
        dtype=np.float32
    )

    embeddings[0, 0] = 1.0
    embeddings[1, 1] = 1.0
    embeddings[2, 0] = -1.0

    chunks = [
        {
            "text": "PCA explanation",
            "metadata": {"page_number": 1}
        },
        {
            "text": "Clustering explanation",
            "metadata": {"page_number": 2}
        },
        {
            "text": "Regression explanation",
            "metadata": {"page_number": 3}
        }
    ]

    query_vector = np.zeros(
        384,
        dtype=np.float32
    )

    query_vector[0] = 1.0

    monkeypatch.setattr(
        search,
        "embed_query",
        lambda query: query_vector
    )

    return embeddings, chunks


def test_correct_ranking(sample_data):

    embeddings, chunks = sample_data

    results = search.semantic_search(
        "What is PCA?",
        embeddings,
        chunks,
        top_k=3
    )

    assert results[0]["text"] == "PCA explanation"

    assert results[1]["text"] == "Clustering explanation"

    assert results[2]["text"] == "Regression explanation"


def test_similarity_scores(sample_data):

    embeddings, chunks = sample_data

    results = search.semantic_search(
        "PCA",
        embeddings,
        chunks,
        top_k=3
    )

    scores = [
        result["similarity_score"]
        for result in results
    ]

    assert np.allclose(scores, [1.0, 0.0, -1.0])


def test_top_k(sample_data):

    embeddings, chunks = sample_data

    results = search.semantic_search(
        "PCA",
        embeddings,
        chunks,
        top_k=2
    )

    assert len(results) == 2


def test_invalid_embedding_shape(sample_data):

    _, chunks = sample_data

    invalid_embeddings = np.zeros((3, 100))

    with pytest.raises(ValueError):

        search.semantic_search(
            "PCA",
            invalid_embeddings,
            chunks
        )


def test_invalid_top_k(sample_data):

    embeddings, chunks = sample_data

    with pytest.raises(ValueError):

        search.semantic_search(
            "PCA",
            embeddings,
            chunks,
            top_k=0
        )