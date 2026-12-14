import pytest

from uuid import UUID
from pydantic import ValidationError

from app.api.schemas import (
    WorkspaceCreateRequest,
    WorkspaceResponse,
    YouTubeIngestionRequest,
    ChatRequest,
    QuizGenerateRequest,
    SubmittedAnswer,
    QuizSubmitRequest
)


WORKSPACE_ID = "91d6346d-04a4-4d63-95fc-3d4a98f0d811"


# Workspace schema tests

def test_valid_workspace():
    request = WorkspaceCreateRequest(
        name="Machine Learning"
    )

    assert request.name == "Machine Learning"


def test_workspace_name_stripped():
    request = WorkspaceCreateRequest(
        name="  Machine Learning  "
    )

    assert request.name == "Machine Learning"


@pytest.mark.parametrize(
    "name", ["", "   ", "a" * 101]
)
def test_invalid_workspace_name(name):
    with pytest.raises(ValidationError):
        WorkspaceCreateRequest(name=name)


def test_workspace_response():
    response = WorkspaceResponse(
        id=WORKSPACE_ID,
        name="Machine Learning"
    )

    assert isinstance(response.id, UUID)


# Chat schema tests

def test_valid_chat_request():
    request = ChatRequest(
        workspace_id=WORKSPACE_ID,
        question="What is PCA?"
    )

    assert request.question == "What is PCA?"
    assert request.retrieval_mode == "advanced"
    assert request.top_k == 5


def test_invalid_workspace_id():
    with pytest.raises(ValidationError):
        ChatRequest(
            workspace_id="invalid-id",
            question="What is PCA?"
        )


@pytest.mark.parametrize(
    "question", ["", "   ", "a" * 2001]
)
def test_invalid_chat_question(question):
    with pytest.raises(ValidationError):
        ChatRequest(
            workspace_id=WORKSPACE_ID,
            question=question
        )


@pytest.mark.parametrize(
    "mode", ["dense", "hybrid", "advanced"]
)
def test_valid_retrieval_modes(mode):
    request = ChatRequest(
        workspace_id=WORKSPACE_ID,
        question="What is PCA?",
        retrieval_mode=mode
    )

    assert request.retrieval_mode == mode


def test_invalid_retrieval_mode():
    with pytest.raises(ValidationError):
        ChatRequest(
            workspace_id=WORKSPACE_ID,
            question="What is PCA?",
            retrieval_mode="invalid"
        )


@pytest.mark.parametrize(
    "top_k", [0, 21, True, "5"]
)
def test_invalid_top_k(top_k):
    with pytest.raises(ValidationError):
        ChatRequest(
            workspace_id=WORKSPACE_ID,
            question="What is PCA?",
            top_k=top_k
        )


def test_extra_fields_rejected():
    with pytest.raises(ValidationError):
        ChatRequest(
            workspace_id=WORKSPACE_ID,
            question="What is PCA?",
            unexpected_field="invalid"
        )


# YouTube ingestion schema tests

def test_valid_youtube_request():
    request = YouTubeIngestionRequest(
        workspace_id=WORKSPACE_ID,
        url="https://youtu.be/wtDDjBOfTZo"
    )

    assert request.url.startswith("https://")


def test_empty_youtube_url():
    with pytest.raises(ValidationError):
        YouTubeIngestionRequest(
            workspace_id=WORKSPACE_ID,
            url=" "
        )


# Quiz generation schema tests

def test_valid_quiz_request():
    request = QuizGenerateRequest(
        workspace_id=WORKSPACE_ID,
        topic="PCA"
    )

    assert request.num_questions == 5
    assert request.difficulty == "moderate"


@pytest.mark.parametrize(
    "count", [0, 11, True, "5"]
)
def test_invalid_question_count(count):
    with pytest.raises(ValidationError):
        QuizGenerateRequest(
            workspace_id=WORKSPACE_ID,
            topic="PCA",
            num_questions=count
        )


def test_invalid_difficulty():
    with pytest.raises(ValidationError):
        QuizGenerateRequest(
            workspace_id=WORKSPACE_ID,
            topic="PCA",
            difficulty="expert"
        )


def test_empty_quiz_topic():
    with pytest.raises(ValidationError):
        QuizGenerateRequest(
            workspace_id=WORKSPACE_ID,
            topic=" "
        )


# Quiz submission schema tests

def test_valid_quiz_submission():
    request = QuizSubmitRequest(
        answers=[
            {
                "question_number": 1,
                "selected_answer": 0
            },
            {
                "question_number": 2,
                "selected_answer": 3
            }
        ]
    )

    assert request.to_answer_dict() == {
        1: 0,
        2: 3
    }


def test_empty_quiz_submission():
    request = QuizSubmitRequest()

    assert request.to_answer_dict() == {}


def test_duplicate_question_numbers():
    with pytest.raises(ValidationError):
        QuizSubmitRequest(
            answers=[
                {
                    "question_number": 1,
                    "selected_answer": 0
                },
                {
                    "question_number": 1,
                    "selected_answer": 2
                }
            ]
        )


@pytest.mark.parametrize(
    "selected_answer", [-1, 4, True, "1"]
)
def test_invalid_selected_answer(selected_answer):
    with pytest.raises(ValidationError):
        SubmittedAnswer(
            question_number=1,
            selected_answer=selected_answer
        )


@pytest.mark.parametrize(
    "question_number", [0, 11, True, "1"]
)
def test_invalid_submitted_question_number(question_number):
    with pytest.raises(ValidationError):
        SubmittedAnswer(
            question_number=question_number,
            selected_answer=0
        )