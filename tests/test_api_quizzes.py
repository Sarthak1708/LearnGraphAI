
from unittest.mock import patch

import pytest

from fastapi.testclient import TestClient

from app.api.main import create_app

from app.api.services.agent_service import (
    AgentExecutionError
)

from app.api.services.workspace_service import (
    WorkspaceNotFoundError
)

from app.api.services.quiz_store import (
    QuizNotFoundError
)

from app.api.services.quiz_service import (
    InvalidQuizSubmissionError
)


MODULE = "app.api.routes.quizzes"

WORKSPACE_ID = "11111111-1111-4111-8111-111111111111"

QUIZ_ID = "22222222-2222-4222-8222-222222222222"


@pytest.fixture
def client():

    with TestClient(create_app()) as test_client:

        yield test_client


@pytest.fixture
def generation_response():

    return {
        "status": "success",
        "quiz_id": QUIZ_ID,
        "workspace_id": WORKSPACE_ID,
        "topic": "PCA",
        "title": "PCA Quiz",
        "difficulty": "moderate",
        "num_questions": 1,

        "questions": [
            {
                "question_number": 1,
                "question": "What is PCA used for?",
                "options": [
                    "Dimensionality reduction",
                    "Encryption",
                    "Routing",
                    "Indexing"
                ]
            }
        ],

        "message": "Successfully generated 1 MCQ.",

        "metrics": {
            "retrieval_time": 1.0,
            "generation_time": 2.0,
            "total_time": 3.5,
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
            "retrieved_chunks": 5,
            "retry_count": 0
        }
    }


@pytest.fixture
def evaluation_response():

    return {
        "status": "success",
        "quiz_id": QUIZ_ID,
        "title": "PCA Quiz",
        "total_questions": 1,
        "attempted_questions": 1,
        "correct_answers": 1,
        "incorrect_answers": 0,
        "unanswered_questions": 0,
        "score": 1,
        "max_score": 1,
        "percentage": 100.0,

        "question_results": [
            {
                "question_number": 1,
                "question": "What is PCA used for?",
                "options": [
                    "Dimensionality reduction",
                    "Encryption",
                    "Routing",
                    "Indexing"
                ],
                "selected_answer": 0,
                "correct_answer": 0,
                "status": "correct",
                "is_correct": True,
                "explanation": (
                    "PCA reduces dimensionality."
                ),
                "source_ids": ["S1"]
            }
        ],

        "sources": [
            {
                "source_id": "S1",
                "source": "sample.pdf",
                "source_type": "pdf",
                "location": "Page 1",
                "page_number": 1
            }
        ],

        "evaluation_time": 0.0002
    }


def generate_request(client, **kwargs):

    payload = {
        "workspace_id": WORKSPACE_ID,
        "topic": "PCA",
        "num_questions": 1,
        "difficulty": "moderate"
    }

    payload.update(kwargs)

    return client.post(
        "/api/v1/quizzes/generate",
        json=payload
    )


def submit_request(client, answers=None):

    if answers is None:

        answers = [
            {
                "question_number": 1,
                "selected_answer": 0
            }
        ]

    return client.post(
        f"/api/v1/quizzes/{QUIZ_ID}/submit",
        json={"answers": answers}
    )


def test_generate_quiz(
    client,
    generation_response
):

    with patch(
        f"{MODULE}.generate_quiz_for_workspace",
        return_value=generation_response
    ) as mocked_service:

        response = generate_request(client)

    assert response.status_code == 200

    assert response.json()["quiz_id"] == QUIZ_ID

    mocked_service.assert_called_once_with(
        workspace_id=WORKSPACE_ID,
        topic="PCA",
        num_questions=1,
        difficulty="moderate"
    )


def test_answer_key_not_exposed(
    client,
    generation_response
):

    with patch(
        f"{MODULE}.generate_quiz_for_workspace",
        return_value=generation_response
    ):

        response = generate_request(client)

    question = response.json()["questions"][0]

    assert "correct_answer" not in question

    assert "explanation" not in question


@pytest.mark.parametrize(
    "difficulty",
    ["easy", "moderate", "hard"]
)
def test_difficulty(
    client,
    generation_response,
    difficulty
):

    generation_response["difficulty"] = difficulty

    with patch(
        f"{MODULE}.generate_quiz_for_workspace",
        return_value=generation_response
    ):

        response = generate_request(
            client,
            difficulty=difficulty
        )

    assert response.status_code == 200

    assert response.json()["difficulty"] == difficulty


@pytest.mark.parametrize(
    "count",
    [0, 11, True, "5"]
)
def test_invalid_question_count(client, count):

    response = generate_request(
        client,
        num_questions=count
    )

    assert response.status_code == 422


def test_invalid_difficulty(client):

    response = generate_request(
        client,
        difficulty="expert"
    )

    assert response.status_code == 422


def test_empty_topic(client):

    response = generate_request(
        client,
        topic=""
    )

    assert response.status_code == 422


def test_invalid_workspace(client):

    response = generate_request(
        client,
        workspace_id="invalid"
    )

    assert response.status_code == 422


def test_workspace_not_found(client):

    with patch(
        f"{MODULE}.generate_quiz_for_workspace",
        side_effect=WorkspaceNotFoundError(
            "Workspace not found."
        )
    ):

        response = generate_request(client)

    assert response.status_code == 404


def test_insufficient_context(
    client,
    generation_response
):

    generation_response.update({
        "status": "insufficient_context",
        "quiz_id": None,
        "title": "",
        "num_questions": 0,
        "questions": []
    })

    with patch(
        f"{MODULE}.generate_quiz_for_workspace",
        return_value=generation_response
    ):

        response = generate_request(client)

    assert response.status_code == 200

    assert response.json()["quiz_id"] is None


def test_generation_failure(client):

    with patch(
        f"{MODULE}.generate_quiz_for_workspace",
        side_effect=AgentExecutionError(
            "Generation failed."
        )
    ):

        response = generate_request(client)

    assert response.status_code == 500


def test_submit_quiz(
    client,
    evaluation_response
):

    with patch(
        f"{MODULE}.submit_quiz_answers",
        return_value=evaluation_response
    ) as mocked_service:

        response = submit_request(client)

    assert response.status_code == 200

    assert response.json()["score"] == 1

    mocked_service.assert_called_once_with(
        quiz_id=QUIZ_ID,
        answers={1: 0}
    )


def test_empty_submission(
    client,
    evaluation_response
):

    evaluation_response.update({
        "attempted_questions": 0,
        "correct_answers": 0,
        "unanswered_questions": 1,
        "score": 0,
        "percentage": 0.0
    })

    evaluation_response["question_results"][0].update({
        "selected_answer": None,
        "status": "unanswered",
        "is_correct": False
    })

    with patch(
        f"{MODULE}.submit_quiz_answers",
        return_value=evaluation_response
    ) as mocked_service:

        response = submit_request(
            client,
            answers=[]
        )

    assert response.status_code == 200

    mocked_service.assert_called_once_with(
        quiz_id=QUIZ_ID,
        answers={}
    )


def test_duplicate_answers(client):

    response = submit_request(
        client,
        answers=[
            {
                "question_number": 1,
                "selected_answer": 0
            },
            {
                "question_number": 1,
                "selected_answer": 1
            }
        ]
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "answer",
    [-1, 4, True, "0"]
)
def test_invalid_answer_index(client, answer):

    response = submit_request(
        client,
        answers=[
            {
                "question_number": 1,
                "selected_answer": answer
            }
        ]
    )

    assert response.status_code == 422


def test_invalid_quiz_uuid(client):

    response = client.post(
        "/api/v1/quizzes/invalid/submit",
        json={"answers": []}
    )

    assert response.status_code == 422


def test_quiz_not_found(client):

    with patch(
        f"{MODULE}.submit_quiz_answers",
        side_effect=QuizNotFoundError(
            "Quiz not found."
        )
    ):

        response = submit_request(client)

    assert response.status_code == 404


def test_invalid_submission(client):

    with patch(
        f"{MODULE}.submit_quiz_answers",
        side_effect=InvalidQuizSubmissionError(
            "Invalid question number."
        )
    ):

        response = submit_request(client)

    assert response.status_code == 400


def test_evaluation_failure(client):

    with patch(
        f"{MODULE}.submit_quiz_answers",
        side_effect=RuntimeError(
            "Internal failure"
        )
    ):

        response = submit_request(client)

    assert response.status_code == 500


def test_evaluation_reveals_answers(
    client,
    evaluation_response
):

    with patch(
        f"{MODULE}.submit_quiz_answers",
        return_value=evaluation_response
    ):

        response = submit_request(client)

    result = response.json()

    assert result["percentage"] == 100.0

    assert (
        result["question_results"][0]["correct_answer"]
        == 0
    )

    assert result["sources"][0]["source_id"] == "S1"


def test_client_cannot_submit_answer_key(client):

    response = client.post(
        f"/api/v1/quizzes/{QUIZ_ID}/submit",
        json={
            "answers": [],
            "correct_answers": [0, 1, 2]
        }
    )

    assert response.status_code == 422
