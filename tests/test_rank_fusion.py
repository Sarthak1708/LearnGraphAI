
import pytest

from app.retrieval.rank_fusion import reciprocal_rank_fusion


def make_dense(chunk_id, score=0.8):

    return {
        "text": f"Content {chunk_id}",
        "metadata": {"chunk_id": chunk_id},
        "similarity_score": score
    }


def make_keyword(chunk_id, score=0.3):

    return {
        "text": f"Content {chunk_id}",
        "metadata": {"chunk_id": chunk_id},
        "keyword_score": score
    }


def test_rrf_score_calculation():

    results = reciprocal_rank_fusion(
        [make_dense("A")],
        [make_keyword("A")]
    )

    expected = 1 / 61 + 1 / 61

    assert results[0]["rrf_score"] == pytest.approx(expected)


def test_duplicate_chunks_are_merged():

    results = reciprocal_rank_fusion(
        [make_dense("A")],
        [make_keyword("A")]
    )

    assert len(results) == 1


def test_fused_ranking():

    dense = [
        make_dense("A"),
        make_dense("B"),
        make_dense("C")
    ]

    keyword = [
        make_keyword("B"),
        make_keyword("D"),
        make_keyword("A")
    ]

    results = reciprocal_rank_fusion(dense, keyword)

    ids = [
        result["metadata"]["chunk_id"]
        for result in results
    ]

    assert ids == ["B", "A", "D", "C"]


def test_empty_keyword_results():

    results = reciprocal_rank_fusion(
        [make_dense("A")],
        []
    )

    assert len(results) == 1
    assert results[0]["keyword_rank"] is None
    assert results[0]["keyword_score"] is None


def test_empty_dense_results():

    results = reciprocal_rank_fusion(
        [],
        [make_keyword("A")]
    )

    assert len(results) == 1
    assert results[0]["dense_rank"] is None
    assert results[0]["similarity_score"] is None


def test_both_results_empty():

    assert reciprocal_rank_fusion([], []) == []


def test_top_k_limit():

    results = reciprocal_rank_fusion(
        [make_dense("A"), make_dense("B")],
        [make_keyword("C")],
        top_k=2
    )

    assert len(results) == 2


def test_original_scores_preserved():

    results = reciprocal_rank_fusion(
        [make_dense("A", 0.75)],
        [make_keyword("A", 0.3)]
    )

    assert results[0]["similarity_score"] == 0.75
    assert results[0]["keyword_score"] == 0.3


def test_invalid_rrf_constant():

    with pytest.raises(ValueError):

        reciprocal_rank_fusion([], [], k=0)


def test_invalid_top_k():

    with pytest.raises(ValueError):

        reciprocal_rank_fusion([], [], top_k=0)


def test_duplicate_within_same_list():

    results = reciprocal_rank_fusion(
        [make_dense("A"), make_dense("A")],
        []
    )

    assert len(results) == 1
    assert results[0]["rrf_score"] == pytest.approx(1 / 61)


def test_input_not_modified():

    dense = [make_dense("A")]

    reciprocal_rank_fusion(dense, [])

    assert "rrf_score" not in dense[0]
    assert "dense_rank" not in dense[0]
