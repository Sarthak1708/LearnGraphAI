
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.agents.state import create_initial_state

from app.agents.graph import build_agent_graph

from app.agents.nodes.generation_node import (
    generation_node
)

from app.agents.nodes.relevance_node import (
    RelevanceResult
)


MODULE = "app.agents.nodes.generation_node"


SAMPLE_NOTES = """
# Overfitting

## Definition

Overfitting occurs when a model learns
the training data too closely. [S1]

## Characteristics

- Poor generalization.
- High training performance. [S1]

## Revision Points

Control model complexity to reduce
overfitting. [S2]
""".strip()


def sample_state():

    state = create_initial_state(
        "Prepare notes on overfitting",
        "workspace-1"
    )

    state["intent"] = "notes"

    state["context_sufficient"] = True

    state["context"] = (
        "[S1] Overfitting occurs when a model "
        "learns training data too closely. "
        "It can have high training performance "
        "and poor generalization.\n\n"
        "[S2] Controlling model complexity "
        "can reduce overfitting."
    )

    state["sources"] = [
        {
            "source_id": "S1",
            "source": "ml.pdf",
            "page_number": 10
        },
        {
            "source_id": "S2",
            "source": "ml.pdf",
            "page_number": 11
        }
    ]

    return state


@pytest.fixture
def mocked_services():

    with (
        patch(f"{MODULE}.NOTES_PROMPT") as notes_prompt,
        patch(f"{MODULE}.RAG_PROMPT") as rag_prompt,
        patch(f"{MODULE}.get_llm") as llm
    ):

        notes_chain = notes_prompt.__or__.return_value

        notes_chain.invoke.return_value = SimpleNamespace(
            content=SAMPLE_NOTES,

            usage_metadata={
                "input_tokens": 150,
                "output_tokens": 100,
                "total_tokens": 250
            }
        )

        rag_chain = rag_prompt.__or__.return_value

        rag_chain.invoke.return_value = SimpleNamespace(
            content="Overfitting affects generalization. [S1]",

            usage_metadata={
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120
            }
        )

        yield {
            "notes_prompt": notes_prompt,
            "rag_prompt": rag_prompt,
            "notes_chain": notes_chain,
            "rag_chain": rag_chain,
            "llm": llm
        }


def test_notes_generation_success(mocked_services):

    result = generation_node(sample_state())

    assert result["status"] == "success"

    assert result["answer"] == SAMPLE_NOTES


def test_notes_prompt_selected(mocked_services):

    generation_node(sample_state())

    mocked_services[
        "notes_chain"
    ].invoke.assert_called_once()

    mocked_services[
        "rag_chain"
    ].invoke.assert_not_called()


def test_qa_prompt_selected(mocked_services):

    state = sample_state()

    state["intent"] = "qa"

    result = generation_node(state)

    assert result["status"] == "success"

    mocked_services[
        "rag_chain"
    ].invoke.assert_called_once()

    mocked_services[
        "notes_chain"
    ].invoke.assert_not_called()


def test_notes_preserve_markdown(mocked_services):

    result = generation_node(sample_state())

    assert "# Overfitting" in result["answer"]

    assert "## Definition" in result["answer"]

    assert "## Revision Points" in result["answer"]


def test_notes_cited_sources(mocked_services):

    result = generation_node(sample_state())

    source_ids = [
        source["source_id"]
        for source in result["sources"]
    ]

    assert source_ids == ["S1", "S2"]


def test_notes_token_tracking(mocked_services):

    result = generation_node(sample_state())

    assert result["input_tokens"] == 150

    assert result["output_tokens"] == 100

    assert result["total_tokens"] == 250

    assert result["generation_time"] >= 0


def test_notes_original_request_preserved(
    mocked_services
):

    state = sample_state()

    state["search_query"] = (
        "Overfitting causes and prevention"
    )

    generation_node(state)

    mocked_services[
        "notes_chain"
    ].invoke.assert_called_once_with({
        "context": state["context"],
        "question": state["question"]
    })


@pytest.mark.parametrize(
    "answer",
    [
        "Notes without citations.",
        "Overfitting explanation. [S99]"
    ]
)
def test_notes_invalid_citations(
    mocked_services,
    answer
):

    mocked_services[
        "notes_chain"
    ].invoke.return_value.content = answer

    result = generation_node(sample_state())

    assert result["status"] == "invalid_citations"

    assert result["sources"] == []


def test_notes_insufficient_context(mocked_services):

    state = sample_state()

    state["context_sufficient"] = False

    result = generation_node(state)

    assert result["status"] == "insufficient_context"

    mocked_services[
        "notes_chain"
    ].invoke.assert_not_called()


def test_notes_llm_abstention(mocked_services):

    mocked_services[
        "notes_chain"
    ].invoke.return_value.content = (
        "INSUFFICIENT_CONTEXT"
    )

    result = generation_node(sample_state())

    assert result["status"] == "insufficient_context"

    assert result["sources"] == []


def test_notes_generation_error(mocked_services):

    mocked_services[
        "notes_chain"
    ].invoke.side_effect = RuntimeError(
        "LLM unavailable"
    )

    result = generation_node(sample_state())

    assert result["status"] == "generation_error"


def test_notes_end_to_end_graph(mocked_services):

    state = sample_state()

    with (
        patch(
            "app.agents.nodes.intent_node.classify_intent",
            return_value="notes"
        ),

        patch(
            "app.agents.nodes.retrieval_node.retrieve_documents",
            return_value=[
                {"text": "Sample overfitting context"}
            ]
        ) as retrieve,

        patch(
            "app.agents.nodes.retrieval_node.build_context",
            return_value=(
                state["context"],
                state["sources"]
            )
        ),

        patch(
            "app.agents.nodes.relevance_node.assess_relevance",
            return_value=RelevanceResult(
                is_sufficient=True,
                reason="Sufficient notes context"
            )
        )
    ):

        graph = build_agent_graph()

        initial_state = create_initial_state(
            "Prepare notes on overfitting",
            "workspace-1"
        )

        result = graph.invoke(initial_state)

        assert result["status"] == "success"

        assert result["intent"] == "notes"

        assert result["answer"] == SAMPLE_NOTES

        assert result["retry_count"] == 0

        assert result["execution_trace"] == [
            "classify_intent",
            "retrieve",
            "assess_relevance",
            "generate_answer",
            "validate_citations"
        ]

        retrieve.assert_called_once()

        mocked_services[
            "notes_chain"
        ].invoke.assert_called_once()
