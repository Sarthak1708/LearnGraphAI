
from unittest.mock import patch

import pytest

from app.api.services import quiz_service as service

from app.api.services.quiz_store import (
    QuizStore,
    QuizNotFoundError
)

from app.api.services.agent_service import (
    AgentExecutionError
)

from app.learning.quiz_schema import (
    QuizResult
)


MODULE = "app.api.services.quiz_service"

WORKSPACE_ID = "11111111-1111-4111-8111-111111111111"


@pytest.fixture
def sample_quiz():

    return {
        "status": "success",
        "title": "PCA Quiz",
        "questions": [
            {
                "question": "What is the purpose of PCA?",
                "options": [
                    "Dimensionality reduction",
                    "Data encryption",
                    "Database indexing",
                    "Network routing"
                ],
                "correct_answer": 0,
                "explanation": (
                    "PCA reduces dimensionality."
                ),
                "source_ids": ["S1"]
            }
        ]
    }


@pytest.fixture
def sample_state(sample_quiz):

    return {
        "status": "success",
        "intent": "quiz",
        "question": "Generate 1 MCQ on PCA",
        "answer": "Successfully generated 1 MCQ.",
        "quiz": sample_quiz,
        "search_query": "PCA",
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

        "retrieved_chunks": [
            {"text": "PCA reduces dimensionality."}
        ],

        "retrieval_time": 1.0,
        "generation_time": 2.0,
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "retry_count": 0,

        "execution_trace": [
            "classify_intent",
            "retrieve",
            "assess_relevance",
            "generate_quiz",
            "validate_quiz"
        ]
    }


@pytest.fixture
def isolated_store():

    store = QuizStore()

    with patch(
        f"{MODULE}.quiz_store",
        store
    ):

        yield store


def generate_sample(sample_state):

    with patch(
        f"{MODULE}.run_agent",
        return_value=(sample_state, 3.5)
    ):

        return service.generate_quiz_for_workspace(
            workspace_id=WORKSPACE_ID,
            topic="PCA",
            num_questions=1,
            difficulty="moderate"
        )


def test_build_quiz_prompt():

    prompt = service.build_quiz_prompt(
        "PCA", 5, "hard"
    )

    assert "5 MCQs" in prompt

    assert "PCA" in prompt

    assert "hard" in prompt


def test_public_questions(sample_quiz):

    quiz = QuizResult.model_validate(
        sample_quiz
    )

    questions = service.format_public_questions(
        quiz
    )

    assert len(questions) == 1

    assert questions[0]["question_number"] == 1

    assert len(questions[0]["options"]) == 4


def test_public_questions_hide_answers(sample_quiz):

    quiz = QuizResult.model_validate(
        sample_quiz
    )

    question = service.format_public_questions(
        quiz
    )[0]

    assert "correct_answer" not in question

    assert "explanation" not in question

    assert "source_ids" not in question


def test_generate_quiz_success(
    sample_state,
    isolated_store
):

    result = generate_sample(sample_state)

    assert result["status"] == "success"

    assert result["num_questions"] == 1

    assert result["quiz_id"] is not None

    assert isolated_store.count() == 1


def test_generated_quiz_stored_with_answers(
    sample_state,
    isolated_store
):

    result = generate_sample(sample_state)

    record = isolated_store.get(
        result["quiz_id"]
    )

    assert (
        record["quiz"]["questions"][0]["correct_answer"]
        == 0
    )


def test_generation_metrics(
    sample_state,
    isolated_store
):

    result = generate_sample(sample_state)

    assert result["metrics"]["total_time"] == 3.5

    assert result["metrics"]["total_tokens"] == 150


def test_insufficient_context(
    sample_state,
    isolated_store
):

    sample_state["status"] = "insufficient_context"

    sample_state["quiz"] = None

    result = generate_sample(sample_state)

    assert result["status"] == "insufficient_context"

    assert result["quiz_id"] is None

    assert result["questions"] == []

    assert isolated_store.count() == 0


def test_wrong_intent(
    sample_state,
    isolated_store
):

    sample_state["intent"] = "qa"

    with pytest.raises(AgentExecutionError):

        generate_sample(sample_state)

    assert isolated_store.count() == 0


@pytest.mark.parametrize(
    "status",
    [
        "generation_error",
        "retrieval_error",
        "invalid_citations"
    ]
)
def test_generation_error(
    sample_state,
    isolated_store,
    status
):

    sample_state["status"] = status

    with pytest.raises(AgentExecutionError):

        generate_sample(sample_state)


def test_missing_quiz(
    sample_state,
    isolated_store
):

    sample_state["quiz"] = None

    with pytest.raises(AgentExecutionError):

        generate_sample(sample_state)


def test_invalid_quiz_structure(
    sample_state,
    isolated_store
):

    sample_state["quiz"]["questions"][0]["options"] = [
        "Only one option"
    ]

    with pytest.raises(AgentExecutionError):

        generate_sample(sample_state)


def test_question_count_mismatch(
    sample_state,
    isolated_store
):

    with patch(
        f"{MODULE}.run_agent",
        return_value=(sample_state, 3.5)
    ):

        with pytest.raises(AgentExecutionError):

            service.generate_quiz_for_workspace(
                WORKSPACE_ID,
                "PCA",
                num_questions=2
            )


def test_invalid_source_reference(
    sample_state,
    isolated_store
):

    sample_state["quiz"]["questions"][0]["source_ids"] = [
        "S99"
    ]

    with pytest.raises(AgentExecutionError):

        generate_sample(sample_state)

    assert isolated_store.count() == 0


@pytest.mark.parametrize(
    "answers,score,percentage",
    [
        ({1: 0}, 1, 100.0),
        ({1: 2}, 0, 0.0),
        ({}, 0, 0.0)
    ]
)
def test_quiz_evaluation(
    sample_state,
    isolated_store,
    answers,
    score,
    percentage
):

    generated = generate_sample(sample_state)

    result = service.submit_quiz_answers(
        generated["quiz_id"],
        answers
    )

    assert result["score"] == score

    assert result["percentage"] == percentage

    assert result["evaluation_time"] >= 0


def test_evaluation_reveals_answers(
    sample_state,
    isolated_store
):

    generated = generate_sample(sample_state)

    result = service.submit_quiz_answers(
        generated["quiz_id"],
        {1: 0}
    )

    question = result["question_results"][0]

    assert question["correct_answer"] == 0

    assert question["explanation"]

    assert result["sources"][0]["source_id"] == "S1"


def test_invalid_question_number(
    sample_state,
    isolated_store
):

    generated = generate_sample(sample_state)

    with pytest.raises(
        service.InvalidQuizSubmissionError
    ):

        service.submit_quiz_answers(
            generated["quiz_id"],
            {2: 0}
        )


def test_missing_quiz_submission(isolated_store):

    with pytest.raises(QuizNotFoundError):

        service.submit_quiz_answers(
            "missing",
            {1: 0}
        )


def test_evaluation_does_not_call_agent(
    sample_state,
    isolated_store
):

    generated = generate_sample(sample_state)

    with patch(
        f"{MODULE}.run_agent"
    ) as agent:

        service.submit_quiz_answers(
            generated["quiz_id"],
            {1: 0}
        )

    agent.assert_not_called()
