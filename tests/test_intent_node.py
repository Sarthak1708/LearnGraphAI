
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from app.agents.state import create_initial_state

from app.agents.nodes.intent_node import (
    IntentResult,
    classify_intent,
    intent_node
)


@pytest.mark.parametrize(
    "intent",
    ["qa", "notes", "quiz", "unsupported"]
)
def test_valid_intent_schema(intent):

    result = IntentResult(intent=intent)

    assert result.intent == intent


def test_invalid_intent_schema():

    with pytest.raises(ValidationError):

        IntentResult(intent="shopping")


def test_missing_intent():

    with pytest.raises(ValidationError):

        IntentResult()


def test_empty_question():

    with pytest.raises(ValueError):

        classify_intent("   ")


@patch(
    "app.agents.nodes.intent_node.get_intent_chain"
)
def test_classify_intent(mock_chain):

    mock_chain.return_value.invoke.return_value = (
        IntentResult(intent="quiz")
    )

    result = classify_intent(
        "Generate 10 MCQs"
    )

    assert result == "quiz"

    mock_chain.return_value.invoke.assert_called_once_with({
        "question": "Generate 10 MCQs"
    })


@patch(
    "app.agents.nodes.intent_node.get_intent_chain"
)
def test_classification_strips_whitespace(mock_chain):

    mock_chain.return_value.invoke.return_value = (
        IntentResult(intent="qa")
    )

    classify_intent("  What is PCA?  ")

    mock_chain.return_value.invoke.assert_called_once_with({
        "question": "What is PCA?"
    })


@patch(
    "app.agents.nodes.intent_node.classify_intent"
)
def test_intent_node_success(mock_classify):

    mock_classify.return_value = "notes"

    state = create_initial_state(
        "Prepare notes on PCA",
        "workspace-1"
    )

    result = intent_node(state)

    assert result["intent"] == "notes"

    assert result["execution_trace"] == [
        "classify_intent"
    ]


@patch(
    "app.agents.nodes.intent_node.classify_intent"
)
def test_intent_node_error(mock_classify):

    mock_classify.side_effect = RuntimeError(
        "API unavailable"
    )

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    result = intent_node(state)

    assert result["status"] == "intent_error"

    assert result["execution_trace"] == [
        "classify_intent_failed"
    ]


@patch(
    "app.agents.nodes.intent_node.classify_intent"
)
def test_existing_execution_trace(mock_classify):

    mock_classify.return_value = "qa"

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    state["execution_trace"] = ["previous_node"]

    result = intent_node(state)

    assert result["execution_trace"] == [
        "previous_node",
        "classify_intent"
    ]

    assert state["execution_trace"] == [
        "previous_node"
    ]
