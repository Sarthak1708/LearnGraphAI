
from unittest.mock import patch

import numpy as np
import pytest

from app.retrieval.reranker import rerank_results


def make_chunk(chunk_id):

    return {
        "text": f"Content {chunk_id}",
        "metadata": {
            "chunk_id": chunk_id
        },
        "rrf_score": 0.03
    }


@patch("app.retrieval.reranker.get_reranker_model")
def test_reranking_order(mock_model):

    mock_model.return_value.predict.return_value = (
        np.array([1.0, 9.0, 4.0])
    )

    chunks = [
        make_chunk("A"),
        make_chunk("B"),
        make_chunk("C")
    ]

    results = rerank_results("test query", chunks)

    ids = [
        result["metadata"]["chunk_id"]
        for result in results
    ]

    assert ids == ["B", "C", "A"]


@patch("app.retrieval.reranker.get_reranker_model")
def test_top_k_limit(mock_model):

    mock_model.return_value.predict.return_value = (
        np.array([1.0, 9.0, 4.0])
    )

    chunks = [
        make_chunk("A"),
        make_chunk("B"),
        make_chunk("C")
    ]

    results = rerank_results(
        "test query",
        chunks,
        top_k=2
    )

    assert len(results) == 2


@patch("app.retrieval.reranker.get_reranker_model")
def test_empty_results(mock_model):

    assert rerank_results("test query", []) == []

    mock_model.assert_not_called()


def test_empty_query():

    with pytest.raises(ValueError):

        rerank_results("", [])


def test_invalid_top_k():

    with pytest.raises(ValueError):

        rerank_results("test query", [], top_k=0)


def test_invalid_batch_size():

    with pytest.raises(ValueError):

        rerank_results(
            "test query",
            [],
            batch_size=0
        )


@patch("app.retrieval.reranker.get_reranker_model")
def test_original_rank_preserved(mock_model):

    mock_model.return_value.predict.return_value = (
        np.array([1.0, 9.0])
    )

    results = rerank_results(
        "test query",
        [make_chunk("A"), make_chunk("B")]
    )

    assert results[0]["original_rank"] == 2
    assert results[0]["reranked_rank"] == 1


@patch("app.retrieval.reranker.get_reranker_model")
def test_metadata_preserved(mock_model):

    mock_model.return_value.predict.return_value = (
        np.array([5.0])
    )

    chunk = make_chunk("A")

    results = rerank_results("test query", [chunk])

    assert results[0]["metadata"] == chunk["metadata"]
    assert results[0]["rrf_score"] == 0.03


@patch("app.retrieval.reranker.get_reranker_model")
def test_input_not_modified(mock_model):

    mock_model.return_value.predict.return_value = (
        np.array([5.0])
    )

    chunk = make_chunk("A")

    rerank_results("test query", [chunk])

    assert "reranker_score" not in chunk
    assert "original_rank" not in chunk


@patch("app.retrieval.reranker.get_reranker_model")
def test_negative_scores(mock_model):

    mock_model.return_value.predict.return_value = (
        np.array([-5.0, -1.0])
    )

    results = rerank_results(
        "test query",
        [make_chunk("A"), make_chunk("B")]
    )

    assert results[0]["metadata"]["chunk_id"] == "B"


@patch("app.retrieval.reranker.get_reranker_model")
def test_invalid_scores(mock_model):

    mock_model.return_value.predict.return_value = (
        np.array([np.nan])
    )

    with pytest.raises(ValueError):

        rerank_results(
            "test query",
            [make_chunk("A")]
        )


@patch("app.retrieval.reranker.get_reranker_model")
def test_tied_scores(mock_model):

    mock_model.return_value.predict.return_value = (
        np.array([5.0, 5.0])
    )

    results = rerank_results(
        "test query",
        [make_chunk("A"), make_chunk("B")]
    )

    assert results[0]["metadata"]["chunk_id"] == "A"


@patch("app.retrieval.reranker.get_reranker_model")
def test_invalid_score_shape(mock_model):

    mock_model.return_value.predict.return_value = (
        np.array([5.0, 6.0])
    )

    with pytest.raises(ValueError):

        rerank_results(
            "test query",
            [make_chunk("A")]
        )
