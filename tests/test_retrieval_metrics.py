
import pytest

from app.evaluation.retrieval_metrics import (
    recall_at_k,
    reciprocal_rank_at_k,
    ndcg_at_k,
    evaluate_retrieval
)


def test_perfect_recall():

    assert recall_at_k(
        ["A", "B", "C"],
        ["A", "B"]
    ) == 1.0


def test_partial_recall():

    assert recall_at_k(
        ["A", "B"],
        ["A", "C"]
    ) == 0.5


def test_zero_recall():

    assert recall_at_k(
        ["A", "B"],
        ["C"]
    ) == 0.0


def test_recall_empty_relevant():

    assert recall_at_k(
        ["A"],
        []
    ) == 0.0


def test_recall_duplicate_chunks():

    assert recall_at_k(
        ["A", "A", "A"],
        ["A", "B"]
    ) == 0.5


def test_reciprocal_rank_first():

    assert reciprocal_rank_at_k(
        ["A", "B"],
        ["A"]
    ) == 1.0


def test_reciprocal_rank_second():

    assert reciprocal_rank_at_k(
        ["A", "B"],
        ["B"]
    ) == 0.5


def test_reciprocal_rank_not_found():

    assert reciprocal_rank_at_k(
        ["A", "B"],
        ["C"]
    ) == 0.0


def test_reciprocal_rank_k_limit():

    assert reciprocal_rank_at_k(
        ["A", "B", "C"],
        ["C"],
        k=2
    ) == 0.0


def test_perfect_ndcg():

    assert ndcg_at_k(
        ["A", "B", "C"],
        ["A", "B"]
    ) == pytest.approx(1.0)


def test_zero_ndcg():

    assert ndcg_at_k(
        ["A", "B"],
        ["C"]
    ) == 0.0


def test_ndcg_ranking_quality():

    good = ndcg_at_k(
        ["A", "B", "C"],
        ["A", "B"]
    )

    poor = ndcg_at_k(
        ["C", "A", "B"],
        ["A", "B"]
    )

    assert good > poor


def test_ndcg_duplicate_chunks():

    score = ndcg_at_k(
        ["A", "A", "A"],
        ["A"]
    )

    assert score == pytest.approx(1.0)


def test_ndcg_empty_relevant():

    assert ndcg_at_k(
        ["A"],
        []
    ) == 0.0


@pytest.mark.parametrize(
    "metric",
    [
        recall_at_k,
        reciprocal_rank_at_k,
        ndcg_at_k
    ]
)
def test_invalid_k(metric):

    with pytest.raises(ValueError):

        metric(
            ["A"],
            ["A"],
            k=0
        )


def test_combined_metrics():

    results = evaluate_retrieval(
        ["A", "B"],
        ["A"]
    )

    assert results["recall"] == 1.0

    assert results["reciprocal_rank"] == 1.0

    assert results["ndcg"] == pytest.approx(1.0)
