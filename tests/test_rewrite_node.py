
from unittest.mock import patch

import pytest

from pydantic import ValidationError

from app.agents.state import create_initial_state

from app.agents.nodes.rewrite_node import (
    RewriteResult,
    rewrite_query,
    rewrite_node
)


MODULE = "app.agents.nodes.rewrite_node"


def sample_state():

    state = create_initial_state(
        "Why does my model memorize data?",
        "workspace-1"
    )

    state["intent"] = "qa"

    state["relevance_reason"] = (
        "The context does not explain overfitting."
    )

    return state


def test_valid_rewrite_schema():

    result = RewriteResult(
        rewritten_query="Overfitting causes"
    )

    assert result.rewritten_query == (
        "Overfitting causes"
    )


def test_empty_rewrite_schema():

    with pytest.raises(ValidationError):

        RewriteResult(
            rewritten_query=""
        )


def test_excessively_long_query():

    with pytest.raises(ValidationError):

        RewriteResult(
            rewritten_query="a" * 501
        )


@patch(f"{MODULE}.get_rewrite_chain")
def test_rewrite_query(mock_chain):

    mock_chain.return_value.invoke.return_value = (
        RewriteResult(
            rewritten_query="Overfitting prevention"
        )
    )

    result = rewrite_query(
        question="Why does my model memorize data?",
        search_query="Model memorization",
        relevance_reason="Missing prevention methods",
        intent="qa"
    )

    assert result == "Overfitting prevention"

    mock_chain.return_value.invoke.assert_called_once_with({
        "question": "Why does my model memorize data?",
        "search_query": "Model memorization",
        "relevance_reason": "Missing prevention methods",
        "intent": "qa"
    })


@patch(f"{MODULE}.get_rewrite_chain")
def test_whitespace_query(mock_chain):

    mock_chain.return_value.invoke.return_value = (
        RewriteResult(
            rewritten_query="   "
        )
    )

    with pytest.raises(ValueError):

        rewrite_query(
            question="What is PCA?",
            search_query="PCA",
            relevance_reason="Insufficient context",
            intent="qa"
        )


@patch(f"{MODULE}.rewrite_query")
def test_successful_rewrite(mock_rewrite):

    mock_rewrite.return_value = (
        "Overfitting causes and prevention"
    )

    state = sample_state()

    result = rewrite_node(state)

    assert result["search_query"] == (
        "Overfitting causes and prevention"
    )

    assert result["retry_count"] == 1
    assert result["status"] == "pending"


@patch(f"{MODULE}.rewrite_query")
def test_original_question_preserved(mock_rewrite):

    mock_rewrite.return_value = "Overfitting"

    state = sample_state()

    result = rewrite_node(state)

    assert "question" not in result

    assert state["question"] == (
        "Why does my model memorize data?"
    )


@patch(f"{MODULE}.rewrite_query")
def test_retry_limit(mock_rewrite):

    state = sample_state()

    state["retry_count"] = 1

    result = rewrite_node(state)

    assert result["status"] == (
        "insufficient_context"
    )

    mock_rewrite.assert_not_called()


@patch(f"{MODULE}.rewrite_query")
def test_rewrite_error(mock_rewrite):

    mock_rewrite.side_effect = RuntimeError(
        "API unavailable"
    )

    state = sample_state()

    result = rewrite_node(state)

    assert result["status"] == "rewrite_error"

    assert result["execution_trace"] == [
        "rewrite_failed"
    ]


@patch(f"{MODULE}.rewrite_query")
def test_preserve_execution_trace(mock_rewrite):

    mock_rewrite.return_value = "Overfitting"

    state = sample_state()

    state["execution_trace"] = [
        "classify_intent",
        "retrieve",
        "assess_relevance"
    ]

    result = rewrite_node(state)

    assert result["execution_trace"] == [
        "classify_intent",
        "retrieve",
        "assess_relevance",
        "rewrite_query"
    ]

    assert len(state["execution_trace"]) == 3
