
from unittest.mock import patch

import pytest

from app.api.services import agent_service as service

from app.api.services.workspace_service import (
    WorkspaceNotFoundError
)


WORKSPACE_ID = "11111111-1111-4111-8111-111111111111"

MODULE = "app.api.services.agent_service"


@pytest.fixture
def sample_state():

    return {

        "status": "success",

        "intent": "qa",

        "question": "What is PCA?",

        "answer": (
            "PCA is a dimensionality reduction "
            "technique. [S1]"
        ),

        "search_query": "What is PCA?",

        "retrieval_mode": "advanced",

        "context_sufficient": True,

        "sources": [
            {
                "source_id": "S1",
                "source": "sample.pdf",
                "source_type": "pdf",
                "location": "Page 1",
                "page_number": 1,
                "similarity_score": 0.95
            }
        ],

        "retrieved_chunks": [
            {"text": "PCA reduces dimensionality."}
        ],

        "retrieval_time": 1.5,

        "generation_time": 2.0,

        "input_tokens": 100,

        "output_tokens": 50,

        "total_tokens": 150,

        "retry_count": 0,

        "execution_trace": [
            "classify_intent",
            "retrieve",
            "assess_relevance",
            "generate_answer",
            "validate_citations"
        ]
    }


def test_format_sources(sample_state):

    sources = service.format_sources(
        sample_state["sources"]
    )

    assert len(sources) == 1

    assert sources[0]["source_id"] == "S1"

    assert sources[0]["page_number"] == 1

    assert sources[0]["slide_number"] is None

    assert "similarity_score" not in sources[0]


def test_format_empty_sources():

    assert service.format_sources([]) == []


def test_build_chat_response(sample_state):

    result = service.build_chat_response(
        sample_state,
        total_time=4.5
    )

    assert result["status"] == "success"

    assert result["intent"] == "qa"

    assert result["answer"] == sample_state["answer"]

    assert len(result["sources"]) == 1

    assert "retrieved_chunks" not in result


def test_response_metrics(sample_state):

    result = service.build_chat_response(
        sample_state,
        total_time=4.5
    )

    metrics = result["metrics"]

    assert metrics["retrieval_time"] == 1.5

    assert metrics["generation_time"] == 2.0

    assert metrics["total_time"] == 4.5

    assert metrics["input_tokens"] == 100

    assert metrics["output_tokens"] == 50

    assert metrics["total_tokens"] == 150

    assert metrics["retrieved_chunks"] == 1

    assert metrics["retry_count"] == 0


def test_execution_trace(sample_state):

    result = service.build_chat_response(
        sample_state,
        total_time=4.5
    )

    assert result["execution_trace"] == (
        sample_state["execution_trace"]
    )


def test_insufficient_context_sources_hidden(
    sample_state
):

    sample_state["status"] = (
        "insufficient_context"
    )

    sample_state["context_sufficient"] = False

    result = service.build_chat_response(
        sample_state,
        total_time=4.5
    )

    assert result["sources"] == []

    assert result["context_sufficient"] is False


def test_run_agent_success(sample_state):

    with (
        patch(
            f"{MODULE}.get_workspace"
        ) as workspace,

        patch(
            f"{MODULE}.get_agent_graph"
        ) as graph
    ):

        graph.return_value.invoke.return_value = (
            sample_state
        )

        result, elapsed = service.run_agent(
            workspace_id=WORKSPACE_ID,
            question="What is PCA?"
        )

    assert result == sample_state

    assert elapsed >= 0

    workspace.assert_called_once_with(
        WORKSPACE_ID
    )

    graph.return_value.invoke.assert_called_once()


def test_run_agent_initial_state(sample_state):

    with (
        patch(
            f"{MODULE}.get_workspace"
        ),

        patch(
            f"{MODULE}.get_agent_graph"
        ) as graph
    ):

        graph.return_value.invoke.return_value = (
            sample_state
        )

        service.run_agent(
            workspace_id=WORKSPACE_ID,
            question="What is PCA?",
            retrieval_mode="hybrid",
            top_k=3
        )

    initial_state = (
        graph.return_value.invoke.call_args.args[0]
    )

    assert initial_state["workspace_id"] == (
        WORKSPACE_ID
    )

    assert initial_state["question"] == (
        "What is PCA?"
    )

    assert initial_state["retrieval_mode"] == (
        "hybrid"
    )

    assert initial_state["top_k"] == 3

    assert initial_state["retry_count"] == 0


def test_workspace_not_found():

    with (
        patch(
            f"{MODULE}.get_workspace",
            side_effect=WorkspaceNotFoundError(
                "Workspace not found."
            )
        ),

        patch(
            f"{MODULE}.get_agent_graph"
        ) as graph
    ):

        with pytest.raises(
            WorkspaceNotFoundError
        ):

            service.run_agent(
                WORKSPACE_ID,
                "What is PCA?"
            )

    graph.assert_not_called()


def test_agent_execution_failure():

    with (
        patch(
            f"{MODULE}.get_workspace"
        ),

        patch(
            f"{MODULE}.get_agent_graph"
        ) as graph
    ):

        graph.return_value.invoke.side_effect = (
            RuntimeError("Graph failed")
        )

        with pytest.raises(
            service.AgentExecutionError
        ):

            service.run_agent(
                WORKSPACE_ID,
                "What is PCA?"
            )


@pytest.mark.parametrize(
    "intent",
    ["qa", "notes"]
)
def test_process_chat_success(
    sample_state,
    intent
):

    sample_state["intent"] = intent

    with patch(
        f"{MODULE}.run_agent",
        return_value=(sample_state, 4.5)
    ):

        result = service.process_chat(
            WORKSPACE_ID,
            "Explain PCA"
        )

    assert result["status"] == "success"

    assert result["intent"] == intent


@pytest.mark.parametrize(
    "status",
    [
        "insufficient_context",
        "unsupported",
        "unsupported_intent"
    ]
)
def test_valid_non_success_statuses(
    sample_state,
    status
):

    sample_state["status"] = status

    with patch(
        f"{MODULE}.run_agent",
        return_value=(sample_state, 4.5)
    ):

        result = service.process_chat(
            WORKSPACE_ID,
            "Sample request"
        )

    assert result["status"] == status

    assert result["sources"] == []


def test_quiz_request_rejected(sample_state):

    sample_state["intent"] = "quiz"

    sample_state["quiz"] = {
        "questions": [
            {"correct_answer": 0}
        ]
    }

    with patch(
        f"{MODULE}.run_agent",
        return_value=(sample_state, 4.5)
    ):

        with pytest.raises(
            service.QuizEndpointRequiredError
        ):

            service.process_chat(
                WORKSPACE_ID,
                "Generate 5 MCQs"
            )


@pytest.mark.parametrize(
    "status",
    [
        "generation_error",
        "retrieval_error",
        "relevance_error",
        "intent_error",
        "rewrite_error",
        "invalid_citations"
    ]
)
def test_agent_error_statuses(
    sample_state,
    status
):

    sample_state["status"] = status

    with patch(
        f"{MODULE}.run_agent",
        return_value=(sample_state, 4.5)
    ):

        with pytest.raises(
            service.AgentExecutionError
        ):

            service.process_chat(
                WORKSPACE_ID,
                "What is PCA?"
            )


def test_graph_cached():

    service.get_agent_graph.cache_clear()

    try:

        with patch(
            f"{MODULE}.build_agent_graph"
        ) as builder:

            first_graph = service.get_agent_graph()

            second_graph = service.get_agent_graph()

            assert first_graph is second_graph

            builder.assert_called_once()

    finally:

        service.get_agent_graph.cache_clear()
