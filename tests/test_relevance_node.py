
from unittest.mock import patch

import pytest

from pydantic import ValidationError

from app.agents.state import create_initial_state

from app.agents.nodes.relevance_node import (
    RelevanceResult,
    assess_relevance,
    relevance_node
)


MODULE = "app.agents.nodes.relevance_node"


def create_retrieved_state():

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    state["intent"] = "qa"

    state["retrieved_chunks"] = [
        {"text": "PCA reduces dimensionality."}
    ]

    state["context"] = (
        "PCA reduces dimensionality."
    )

    return state


@pytest.mark.parametrize(
    "value",
    [True, False]
)
def test_valid_relevance_schema(value):

    result = RelevanceResult(
        is_sufficient=value,
        reason="Test reason"
    )

    assert result.is_sufficient is value


def test_invalid_boolean():

    with pytest.raises(ValidationError):

        RelevanceResult(
            is_sufficient="false",
            reason="Test reason"
        )


def test_empty_reason():

    with pytest.raises(ValidationError):

        RelevanceResult(
            is_sufficient=True,
            reason=""
        )


@patch(f"{MODULE}.get_relevance_chain")
def test_empty_context_skips_llm(mock_chain):

    result = assess_relevance(
        question="What is PCA?",
        context="",
        intent="qa"
    )

    assert result.is_sufficient is False

    mock_chain.assert_not_called()


@patch(f"{MODULE}.get_relevance_chain")
def test_assess_relevance(mock_chain):

    mock_chain.return_value.invoke.return_value = (
        RelevanceResult(
            is_sufficient=True,
            reason="Context explains PCA."
        )
    )

    result = assess_relevance(
        question="What is PCA?",
        context="PCA reduces dimensionality.",
        intent="qa"
    )

    assert result.is_sufficient is True

    mock_chain.return_value.invoke.assert_called_once_with({
        "question": "What is PCA?",
        "context": "PCA reduces dimensionality.",
        "intent": "qa"
    })


@patch(f"{MODULE}.assess_relevance")
def test_sufficient_context(mock_assess):

    mock_assess.return_value = RelevanceResult(
        is_sufficient=True,
        reason="Relevant information available."
    )

    state = create_retrieved_state()

    result = relevance_node(state)

    assert result["context_sufficient"] is True

    assert result["relevance_reason"] == (
        "Relevant information available."
    )


@patch(f"{MODULE}.assess_relevance")
def test_insufficient_context(mock_assess):

    mock_assess.return_value = RelevanceResult(
        is_sufficient=False,
        reason="Missing required information."
    )

    state = create_retrieved_state()

    result = relevance_node(state)

    assert result["context_sufficient"] is False

    assert result["relevance_reason"] == (
        "Missing required information."
    )


@patch(f"{MODULE}.assess_relevance")
def test_no_retrieved_chunks(mock_assess):

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    result = relevance_node(state)

    assert result["context_sufficient"] is False

    mock_assess.assert_not_called()


@patch(f"{MODULE}.assess_relevance")
def test_relevance_error(mock_assess):

    mock_assess.side_effect = RuntimeError(
        "LLM API unavailable"
    )

    state = create_retrieved_state()

    result = relevance_node(state)

    assert result["status"] == "relevance_error"
    assert result["context_sufficient"] is False

    assert result["execution_trace"] == [
        "assess_relevance_failed"
    ]


@patch(f"{MODULE}.assess_relevance")
def test_original_question_used(mock_assess):

    mock_assess.return_value = RelevanceResult(
        is_sufficient=True,
        reason="Sufficient context."
    )

    state = create_retrieved_state()

    state["search_query"] = (
        "Principal component analysis"
    )

    relevance_node(state)

    mock_assess.assert_called_once_with(
        question="What is PCA?",
        context="PCA reduces dimensionality.",
        intent="qa"
    )


@patch(f"{MODULE}.assess_relevance")
def test_preserve_execution_trace(mock_assess):

    mock_assess.return_value = RelevanceResult(
        is_sufficient=True,
        reason="Sufficient context."
    )

    state = create_retrieved_state()

    state["execution_trace"] = [
        "classify_intent",
        "retrieve"
    ]

    result = relevance_node(state)

    assert result["execution_trace"] == [
        "classify_intent",
        "retrieve",
        "assess_relevance"
    ]
