
from unittest.mock import patch

import httpx
import pytest

from frontend.api_client import (
    LearnGraphAPI,
    APIClientError,
    AGENT_TIMEOUT,
    INGESTION_TIMEOUT
)


MODULE = "frontend.api_client.httpx.request"

WORKSPACE_ID = "11111111-1111-4111-8111-111111111111"

QUIZ_ID = "22222222-2222-4222-8222-222222222222"


@pytest.fixture
def client():

    return LearnGraphAPI()


def mock_response(
    payload,
    status_code=200
):

    return httpx.Response(
        status_code=status_code,
        json=payload
    )


def test_default_base_url(client):

    assert client.base_url == (
        "http://127.0.0.1:8000"
    )


def test_trailing_slash_removed():

    client = LearnGraphAPI(
        "http://localhost:8000/"
    )

    assert client.base_url == (
        "http://localhost:8000"
    )


def test_health(client):

    with patch(
        MODULE,
        return_value=mock_response({
            "status": "healthy"
        })
    ) as request:

        result = client.health()

    assert result["status"] == "healthy"

    request.assert_called_once_with(
        method="GET",
        url="http://127.0.0.1:8000/health",
        timeout=5.0
    )


def test_application_info(client):

    with patch(
        MODULE,
        return_value=mock_response({
            "name": "LearnGraph AI"
        })
    ):

        result = client.application_info()

    assert result["name"] == "LearnGraph AI"


def test_list_workspaces(client):

    with patch(
        MODULE,
        return_value=mock_response([])
    ) as request:

        client.list_workspaces()

    assert request.call_args.kwargs["method"] == "GET"

    assert request.call_args.kwargs["url"].endswith(
        "/api/v1/workspaces"
    )


def test_create_workspace(client):

    with patch(
        MODULE,
        return_value=mock_response(
            {"id": WORKSPACE_ID},
            status_code=201
        )
    ) as request:

        client.create_workspace("Machine Learning")

    assert request.call_args.kwargs["json"] == {
        "name": "Machine Learning"
    }


def test_list_sources(client):

    with patch(
        MODULE,
        return_value=mock_response([])
    ) as request:

        client.list_sources(WORKSPACE_ID)

    assert request.call_args.kwargs["url"].endswith(
        f"/workspaces/{WORKSPACE_ID}/sources"
    )


def test_upload_source(client):

    with patch(
        MODULE,
        return_value=mock_response(
            {"status": "success"},
            status_code=201
        )
    ) as request:

        client.upload_source(
            workspace_id=WORKSPACE_ID,
            filename="sample.pdf",
            file_content=b"sample content",
            content_type="application/pdf"
        )

    kwargs = request.call_args.kwargs

    assert kwargs["data"] == {
        "workspace_id": WORKSPACE_ID
    }

    assert kwargs["files"]["file"] == (
        "sample.pdf",
        b"sample content",
        "application/pdf"
    )

    assert kwargs["timeout"] == INGESTION_TIMEOUT


def test_ingest_youtube(client):

    url = "https://youtu.be/wtDDjBOfTZo"

    with patch(
        MODULE,
        return_value=mock_response({
            "status": "success"
        })
    ) as request:

        client.ingest_youtube(
            WORKSPACE_ID,
            url
        )

    assert request.call_args.kwargs["json"] == {
        "workspace_id": WORKSPACE_ID,
        "url": url
    }


def test_chat_default_parameters(client):

    with patch(
        MODULE,
        return_value=mock_response({
            "status": "success"
        })
    ) as request:

        client.chat(
            WORKSPACE_ID,
            "What is PCA?"
        )

    kwargs = request.call_args.kwargs

    assert kwargs["json"] == {
        "workspace_id": WORKSPACE_ID,
        "question": "What is PCA?",
        "retrieval_mode": "advanced",
        "top_k": 5
    }

    assert kwargs["timeout"] == AGENT_TIMEOUT


@pytest.mark.parametrize(
    "mode",
    ["dense", "hybrid", "advanced"]
)
def test_chat_retrieval_modes(client, mode):

    with patch(
        MODULE,
        return_value=mock_response({})
    ) as request:

        client.chat(
            WORKSPACE_ID,
            "Explain PCA",
            retrieval_mode=mode,
            top_k=3
        )

    payload = request.call_args.kwargs["json"]

    assert payload["retrieval_mode"] == mode

    assert payload["top_k"] == 3


def test_generate_quiz(client):

    with patch(
        MODULE,
        return_value=mock_response({
            "quiz_id": QUIZ_ID
        })
    ) as request:

        client.generate_quiz(
            WORKSPACE_ID,
            "PCA",
            num_questions=3,
            difficulty="hard"
        )

    assert request.call_args.kwargs["json"] == {
        "workspace_id": WORKSPACE_ID,
        "topic": "PCA",
        "num_questions": 3,
        "difficulty": "hard"
    }


def test_submit_quiz(client):

    with patch(
        MODULE,
        return_value=mock_response({
            "score": 2
        })
    ) as request:

        client.submit_quiz(
            QUIZ_ID,
            {3: 2, 1: 0}
        )

    kwargs = request.call_args.kwargs

    assert kwargs["url"].endswith(
        f"/quizzes/{QUIZ_ID}/submit"
    )

    assert kwargs["json"] == {
        "answers": [
            {
                "question_number": 1,
                "selected_answer": 0
            },
            {
                "question_number": 3,
                "selected_answer": 2
            }
        ]
    }


def test_submit_empty_quiz(client):

    with patch(
        MODULE,
        return_value=mock_response({})
    ) as request:

        client.submit_quiz(
            QUIZ_ID,
            {}
        )

    assert request.call_args.kwargs["json"] == {
        "answers": []
    }


def test_connection_error(client):

    with patch(
        MODULE,
        side_effect=httpx.ConnectError(
            "Connection refused"
        )
    ):

        with pytest.raises(
            APIClientError,
            match="Unable to connect"
        ):

            client.health()


def test_timeout_error(client):

    with patch(
        MODULE,
        side_effect=httpx.ReadTimeout(
            "Request timed out"
        )
    ):

        with pytest.raises(
            APIClientError,
            match="timed out"
        ):

            client.health()


def test_network_error(client):

    with patch(
        MODULE,
        side_effect=httpx.RequestError(
            "Network failure"
        )
    ):

        with pytest.raises(
            APIClientError,
            match="network error"
        ):

            client.health()


@pytest.mark.parametrize(
    "status_code",
    [400, 404, 409, 415, 500]
)
def test_http_error(client, status_code):

    with patch(
        MODULE,
        return_value=mock_response(
            {"detail": "Request failed"},
            status_code=status_code
        )
    ):

        with pytest.raises(
            APIClientError
        ) as error:

            client.health()

    assert error.value.status_code == status_code

    assert str(error.value) == "Request failed"


def test_validation_error(client):

    payload = {
        "detail": [
            {
                "loc": ["body", "question"],
                "msg": "Field required"
            }
        ]
    }

    with patch(
        MODULE,
        return_value=mock_response(
            payload,
            status_code=422
        )
    ):

        with pytest.raises(
            APIClientError
        ) as error:

            client.health()

    assert error.value.status_code == 422

    assert "body.question" in str(error.value)

    assert "Field required" in str(error.value)


def test_invalid_json_response(client):

    response = httpx.Response(
        status_code=502,
        text="Bad Gateway"
    )

    with patch(
        MODULE,
        return_value=response
    ):

        with pytest.raises(
            APIClientError,
            match="invalid response"
        ):

            client.health()


def test_insufficient_context_is_valid(client):

    payload = {
        "status": "insufficient_context",
        "answer": "Insufficient source information."
    }

    with patch(
        MODULE,
        return_value=mock_response(payload)
    ):

        result = client.chat(
            WORKSPACE_ID,
            "Unrelated question"
        )

    assert result["status"] == "insufficient_context"
