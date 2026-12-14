
from unittest.mock import patch

import pytest

from fastapi.testclient import TestClient

from app.api.main import create_app

from app.api.services.agent_service import (
    AgentExecutionError,
    QuizEndpointRequiredError
)

from app.api.services.workspace_service import (
    WorkspaceNotFoundError
)


WORKSPACE_ID = "11111111-1111-4111-8111-111111111111"

ROUTE_MODULE = "app.api.routes.chat"


@pytest.fixture
def client():

    with TestClient(create_app()) as test_client:

        yield test_client


@pytest.fixture
def sample_response():

    return {

        "status": "success",

        "intent": "qa",

        "question": "What is PCA?",

        "answer": (
            "PCA reduces dimensionality. [S1]"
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
                "page_number": 1
            }
        ],

        "metrics": {
            "retrieval_time": 1.5,
            "generation_time": 2.0,
            "total_time": 4.5,
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "retrieved_chunks": 5,
            "retry_count": 0
        },

        "execution_trace": [
            "classify_intent",
            "retrieve",
            "assess_relevance",
            "generate_answer",
            "validate_citations"
        ]
    }


def send_chat_request(client, **kwargs):

    payload = {
        "workspace_id": WORKSPACE_ID,
        "question": "What is PCA?"
    }

    payload.update(kwargs)

    return client.post(
        "/api/v1/chat",
        json=payload
    )


def test_chat_success(
    client,
    sample_response
):

    with patch(
        f"{ROUTE_MODULE}.process_chat",
        return_value=sample_response
    ) as mocked_service:

        response = send_chat_request(client)

    assert response.status_code == 200

    assert response.json()["status"] == "success"

    assert response.json()["intent"] == "qa"

    mocked_service.assert_called_once_with(
        workspace_id=WORKSPACE_ID,
        question="What is PCA?",
        retrieval_mode="advanced",
        top_k=5
    )


def test_notes_generation(
    client,
    sample_response
):

    sample_response["intent"] = "notes"

    sample_response["answer"] = (
        "# PCA Study Notes\n"
        "PCA reduces dimensionality. [S1]"
    )

    with patch(
        f"{ROUTE_MODULE}.process_chat",
        return_value=sample_response
    ):

        response = send_chat_request(
            client,
            question="Generate notes on PCA"
        )

    assert response.status_code == 200

    assert response.json()["intent"] == "notes"

    assert "# PCA Study Notes" in (
        response.json()["answer"]
    )


@pytest.mark.parametrize(
    "mode",
    ["dense", "hybrid", "advanced"]
)
def test_retrieval_modes(
    client,
    sample_response,
    mode
):

    sample_response["retrieval_mode"] = mode

    with patch(
        f"{ROUTE_MODULE}.process_chat",
        return_value=sample_response
    ) as mocked_service:

        response = send_chat_request(
            client,
            retrieval_mode=mode
        )

    assert response.status_code == 200

    assert response.json()["retrieval_mode"] == mode

    assert (
        mocked_service.call_args.kwargs[
            "retrieval_mode"
        ] == mode
    )


def test_custom_top_k(
    client,
    sample_response
):

    with patch(
        f"{ROUTE_MODULE}.process_chat",
        return_value=sample_response
    ) as mocked_service:

        response = send_chat_request(
            client,
            top_k=3
        )

    assert response.status_code == 200

    assert (
        mocked_service.call_args.kwargs["top_k"]
        == 3
    )


@pytest.mark.parametrize(
    "question",
    ["", "   ", "a" * 2001]
)
def test_invalid_question(
    client,
    question
):

    with patch(
        f"{ROUTE_MODULE}.process_chat"
    ) as mocked_service:

        response = send_chat_request(
            client,
            question=question
        )

    assert response.status_code == 422

    mocked_service.assert_not_called()


def test_invalid_workspace_id(client):

    response = send_chat_request(
        client,
        workspace_id="invalid"
    )

    assert response.status_code == 422


def test_invalid_retrieval_mode(client):

    response = send_chat_request(
        client,
        retrieval_mode="invalid"
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "top_k",
    [0, 21, True, "5"]
)
def test_invalid_top_k(
    client,
    top_k
):

    response = send_chat_request(
        client,
        top_k=top_k
    )

    assert response.status_code == 422


def test_insufficient_context(
    client,
    sample_response
):

    sample_response["status"] = (
        "insufficient_context"
    )

    sample_response["context_sufficient"] = False

    sample_response["sources"] = []

    sample_response["answer"] = (
        "Insufficient source information."
    )

    with patch(
        f"{ROUTE_MODULE}.process_chat",
        return_value=sample_response
    ):

        response = send_chat_request(client)

    assert response.status_code == 200

    assert response.json()["status"] == (
        "insufficient_context"
    )

    assert response.json()["sources"] == []


def test_unsupported_request(
    client,
    sample_response
):

    sample_response["status"] = "unsupported"

    sample_response["intent"] = "unsupported"

    sample_response["sources"] = []

    with patch(
        f"{ROUTE_MODULE}.process_chat",
        return_value=sample_response
    ):

        response = send_chat_request(
            client,
            question="Book a flight"
        )

    assert response.status_code == 200

    assert response.json()["intent"] == (
        "unsupported"
    )


def test_workspace_not_found(client):

    with patch(
        f"{ROUTE_MODULE}.process_chat",
        side_effect=WorkspaceNotFoundError(
            "Workspace not found."
        )
    ):

        response = send_chat_request(client)

    assert response.status_code == 404


def test_quiz_request_rejected(client):

    with patch(
        f"{ROUTE_MODULE}.process_chat",
        side_effect=QuizEndpointRequiredError(
            "Use the quiz endpoint."
        )
    ):

        response = send_chat_request(
            client,
            question="Generate 5 MCQs"
        )

    assert response.status_code == 400


def test_agent_execution_error(client):

    with patch(
        f"{ROUTE_MODULE}.process_chat",
        side_effect=AgentExecutionError(
            "Agent execution failed."
        )
    ):

        response = send_chat_request(client)

    assert response.status_code == 500


def test_unexpected_error_hidden(client):

    with patch(
        f"{ROUTE_MODULE}.process_chat",
        side_effect=RuntimeError(
            "Private internal error"
        )
    ):

        response = send_chat_request(client)

    assert response.status_code == 500

    assert "Private internal error" not in (
        response.text
    )


def test_response_citations(
    client,
    sample_response
):

    with patch(
        f"{ROUTE_MODULE}.process_chat",
        return_value=sample_response
    ):

        response = send_chat_request(client)

    source = response.json()["sources"][0]

    assert source["source_id"] == "S1"

    assert source["page_number"] == 1

    assert source["slide_number"] is None


def test_response_metrics(
    client,
    sample_response
):

    with patch(
        f"{ROUTE_MODULE}.process_chat",
        return_value=sample_response
    ):

        response = send_chat_request(client)

    metrics = response.json()["metrics"]

    assert metrics["total_tokens"] == 150

    assert metrics["total_time"] == 4.5

    assert metrics["retrieved_chunks"] == 5


def test_response_execution_trace(
    client,
    sample_response
):

    with patch(
        f"{ROUTE_MODULE}.process_chat",
        return_value=sample_response
    ):

        response = send_chat_request(client)

    assert response.json()["execution_trace"] == (
        sample_response["execution_trace"]
    )
