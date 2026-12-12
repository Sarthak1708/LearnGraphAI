
from unittest.mock import patch

import pytest

from app.agents.state import create_initial_state
from app.agents.graph import build_agent_graph

from app.agents.nodes.relevance_node import (
    RelevanceResult
)


@pytest.fixture
def mocked_services():

    with (
        patch(
            "app.agents.nodes.intent_node.classify_intent"
        ) as intent,

        patch(
            "app.agents.nodes.retrieval_node.retrieve_documents"
        ) as retrieve,

        patch(
            "app.agents.nodes.retrieval_node.build_context"
        ) as context,

        patch(
            "app.agents.nodes.relevance_node.assess_relevance"
        ) as relevance,

        patch(
            "app.agents.nodes.rewrite_node.rewrite_query"
        ) as rewrite
    ):

        intent.return_value = "notes"

        retrieve.return_value = [
            {"text": "Sample retrieved information"}
        ]

        context.return_value = (
            "Sample context",
            [{"source_id": "S1"}]
        )

        relevance.return_value = RelevanceResult(
            is_sufficient=True,
            reason="Sufficient information"
        )

        rewrite.return_value = (
            "Improved search query"
        )

        yield {
            "intent": intent,
            "retrieve": retrieve,
            "context": context,
            "relevance": relevance,
            "rewrite": rewrite
        }


def run_graph():

    graph = build_agent_graph()

    state = create_initial_state(
        "What is PCA?",
        "workspace-1"
    )

    return graph.invoke(state)


def test_normal_retrieval(mocked_services):

    result = run_graph()

    assert result["status"] == (
        "ready_for_generation"
    )

    assert result["retry_count"] == 0

    mocked_services["retrieve"].assert_called_once()

    mocked_services["rewrite"].assert_not_called()


def test_successful_corrective_retrieval(
    mocked_services
):

    mocked_services["relevance"].side_effect = [
        RelevanceResult(
            is_sufficient=False,
            reason="Missing information"
        ),
        RelevanceResult(
            is_sufficient=True,
            reason="Information found after rewriting"
        )
    ]

    result = run_graph()

    assert result["status"] == (
        "ready_for_generation"
    )

    assert result["retry_count"] == 1

    assert mocked_services["retrieve"].call_count == 2

    assert mocked_services["relevance"].call_count == 2

    mocked_services["rewrite"].assert_called_once()

    assert result["search_query"] == (
        "Improved search query"
    )

    assert result["question"] == "What is PCA?"

    assert result["execution_trace"] == [
        "classify_intent",
        "retrieve",
        "assess_relevance",
        "rewrite_query",
        "retrieve",
        "assess_relevance",
        "ready_for_generation"
    ]


def test_abstention_after_retry(mocked_services):

    mocked_services["relevance"].return_value = (
        RelevanceResult(
            is_sufficient=False,
            reason="Information unavailable"
        )
    )

    result = run_graph()

    assert result["status"] == (
        "insufficient_context"
    )

    assert result["retry_count"] == 1

    assert mocked_services["retrieve"].call_count == 2

    mocked_services["rewrite"].assert_called_once()

    assert result["execution_trace"][-1] == "abstain"


def test_unsupported_request(mocked_services):

    mocked_services["intent"].return_value = (
        "unsupported"
    )

    result = run_graph()

    assert result["status"] == "unsupported"

    mocked_services["retrieve"].assert_not_called()

    mocked_services["relevance"].assert_not_called()

    mocked_services["rewrite"].assert_not_called()


def test_intent_error(mocked_services):

    mocked_services["intent"].side_effect = (
        RuntimeError("Classification failed")
    )

    result = run_graph()

    assert result["status"] == "intent_error"

    mocked_services["retrieve"].assert_not_called()

    assert result["execution_trace"][-1] == (
        "error_handler"
    )


def test_retrieval_error(mocked_services):

    mocked_services["retrieve"].side_effect = (
        RuntimeError("Database unavailable")
    )

    result = run_graph()

    assert result["status"] == "retrieval_error"

    mocked_services["relevance"].assert_not_called()

    mocked_services["rewrite"].assert_not_called()


def test_relevance_error(mocked_services):

    mocked_services["relevance"].side_effect = (
        RuntimeError("Assessment failed")
    )

    result = run_graph()

    assert result["status"] == "relevance_error"

    mocked_services["rewrite"].assert_not_called()

    assert result["execution_trace"][-1] == (
        "error_handler"
    )


def test_rewrite_error(mocked_services):

    mocked_services["relevance"].return_value = (
        RelevanceResult(
            is_sufficient=False,
            reason="Insufficient context"
        )
    )

    mocked_services["rewrite"].side_effect = (
        RuntimeError("Rewriting failed")
    )

    result = run_graph()

    assert result["status"] == "rewrite_error"

    assert mocked_services["retrieve"].call_count == 1

    assert result["execution_trace"][-1] == (
        "error_handler"
    )


def test_corrective_retrieval_uses_new_query(
    mocked_services
):

    mocked_services["relevance"].side_effect = [
        RelevanceResult(
            is_sufficient=False,
            reason="Missing information"
        ),
        RelevanceResult(
            is_sufficient=True,
            reason="Information found"
        )
    ]

    run_graph()

    calls = mocked_services["retrieve"].call_args_list

    assert calls[0].kwargs["query"] == "What is PCA?"

    assert calls[1].kwargs["query"] == (
        "Improved search query"
    )


def test_empty_retrieval_abstains(mocked_services):

    mocked_services["retrieve"].return_value = []

    result = run_graph()

    assert result["status"] == (
        "insufficient_context"
    )

    assert result["retry_count"] == 1

    assert mocked_services["retrieve"].call_count == 2

    mocked_services["relevance"].assert_not_called()

    mocked_services["rewrite"].assert_called_once()
