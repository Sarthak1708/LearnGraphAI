
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.agents.state import create_initial_state

from app.agents.nodes.generation_node import (
    generation_node
)


MODULE = "app.agents.nodes.generation_node"


def sample_state():

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    state["intent"] = "qa"
    state["context_sufficient"] = True

    state["context"] = (
        "[S1] PCA reduces dimensionality."
    )

    state["sources"] = [
        {
            "source_id": "S1",
            "source": "ml.pdf",
            "page_number": 14
        },
        {
            "source_id": "S2",
            "source": "ml.pdf",
            "page_number": 15
        }
    ]

    return state


@pytest.fixture
def mocked_chain():

    with (
        patch(f"{MODULE}.RAG_PROMPT") as prompt,
        patch(f"{MODULE}.get_llm") as llm
    ):

        chain = prompt.__or__.return_value

        chain.invoke.return_value = SimpleNamespace(
            content="PCA reduces dimensionality. [S1]",
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120
            }
        )

        yield chain


def test_successful_generation(mocked_chain):

    result = generation_node(sample_state())

    assert result["status"] == "success"

    assert result["answer"] == (
        "PCA reduces dimensionality. [S1]"
    )


def test_only_cited_sources_returned(mocked_chain):

    result = generation_node(sample_state())

    assert len(result["sources"]) == 1

    assert result["sources"][0]["source_id"] == "S1"


def test_original_question_used(mocked_chain):

    state = sample_state()

    state["search_query"] = (
        "Principal component analysis"
    )

    generation_node(state)

    mocked_chain.invoke.assert_called_once_with({
        "context": state["context"],
        "question": "What is PCA?"
    })


def test_token_tracking(mocked_chain):

    result = generation_node(sample_state())

    assert result["input_tokens"] == 100
    assert result["output_tokens"] == 20
    assert result["total_tokens"] == 120


def test_missing_token_metadata(mocked_chain):

    mocked_chain.invoke.return_value.usage_metadata = None

    result = generation_node(sample_state())

    assert result["status"] == "success"

    assert result["input_tokens"] == 0
    assert result["output_tokens"] == 0
    assert result["total_tokens"] == 0


def test_accumulated_token_usage(mocked_chain):

    state = sample_state()

    state["input_tokens"] = 50
    state["output_tokens"] = 10
    state["total_tokens"] = 60

    result = generation_node(state)

    assert result["input_tokens"] == 150
    assert result["output_tokens"] == 30
    assert result["total_tokens"] == 180


def test_generation_time(mocked_chain):

    result = generation_node(sample_state())

    assert result["generation_time"] >= 0


def test_insufficient_context_skips_llm(mocked_chain):

    state = sample_state()

    state["context_sufficient"] = False

    result = generation_node(state)

    assert result["status"] == "insufficient_context"

    mocked_chain.invoke.assert_not_called()


def test_empty_context_skips_llm(mocked_chain):

    state = sample_state()

    state["context"] = ""

    result = generation_node(state)

    assert result["status"] == "insufficient_context"

    mocked_chain.invoke.assert_not_called()


@pytest.mark.parametrize(
    "answer",
    ["", "INSUFFICIENT_CONTEXT"]
)
def test_llm_abstention(mocked_chain, answer):

    mocked_chain.invoke.return_value.content = answer

    result = generation_node(sample_state())

    assert result["status"] == "insufficient_context"

    assert result["sources"] == []


@pytest.mark.parametrize(
    "answer",
    [
        "PCA reduces dimensionality. [S9]",
        "PCA reduces dimensionality."
    ]
)
def test_invalid_citations(mocked_chain, answer):

    mocked_chain.invoke.return_value.content = answer

    result = generation_node(sample_state())

    assert result["status"] == "invalid_citations"

    assert result["sources"] == []


def test_generation_error(mocked_chain):

    mocked_chain.invoke.side_effect = RuntimeError(
        "API unavailable"
    )

    result = generation_node(sample_state())

    assert result["status"] == "generation_error"

    assert result["execution_trace"][-1] == (
        "generation_failed"
    )


@pytest.mark.parametrize(
    "intent",
    ["notes", "quiz"]
)
def test_future_generation_placeholder(
    mocked_chain,
    intent
):

    state = sample_state()

    state["intent"] = intent

    result = generation_node(state)

    assert result["status"] == (
        "ready_for_generation"
    )

    mocked_chain.invoke.assert_not_called()


def test_preserve_execution_trace(mocked_chain):

    state = sample_state()

    state["execution_trace"] = [
        "classify_intent",
        "retrieve",
        "assess_relevance"
    ]

    result = generation_node(state)

    assert result["execution_trace"] == [
        "classify_intent",
        "retrieve",
        "assess_relevance",
        "generate_answer",
        "validate_citations"
    ]

    assert len(state["execution_trace"]) == 3
