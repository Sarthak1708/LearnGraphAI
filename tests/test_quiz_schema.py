
from copy import deepcopy

import pytest

from pydantic import ValidationError

from app.learning.quiz_schema import (
    QuizQuestion,
    QuizResult
)


def sample_question():

    return {
        "question": "What is PCA used for?",

        "options": [
            "Classification",
            "Dimensionality reduction",
            "Data augmentation",
            "Hyperparameter tuning"
        ],

        "correct_answer": 1,

        "explanation": (
            "PCA reduces dimensionality."
        ),

        "source_ids": ["S1"]
    }


def test_valid_question():

    question = QuizQuestion(
        **sample_question()
    )

    assert len(question.options) == 4

    assert question.correct_answer == 1


@pytest.mark.parametrize(
    "options",
    [
        ["A", "B", "C"],
        ["A", "B", "C", "D", "E"],
        ["A", "A", "C", "D"],
        ["A", "a", "C", "D"],
        ["A", "", "C", "D"]
    ]
)
def test_invalid_options(options):

    data = sample_question()

    data["options"] = options

    with pytest.raises(ValidationError):

        QuizQuestion(**data)


@pytest.mark.parametrize(
    "answer",
    [-1, 4, 1.5, "1", True]
)
def test_invalid_answer_index(answer):

    data = sample_question()

    data["correct_answer"] = answer

    with pytest.raises(ValidationError):

        QuizQuestion(**data)


@pytest.mark.parametrize(
    "field",
    ["question", "explanation"]
)
def test_empty_text(field):

    data = sample_question()

    data[field] = "   "

    with pytest.raises(ValidationError):

        QuizQuestion(**data)


@pytest.mark.parametrize(
    "source_ids",
    [
        [],
        ["S0"],
        ["X1"],
        ["[S1]"]
    ]
)
def test_invalid_source_ids(source_ids):

    data = sample_question()

    data["source_ids"] = source_ids

    with pytest.raises(ValidationError):

        QuizQuestion(**data)


def test_duplicate_source_ids_removed():

    data = sample_question()

    data["source_ids"] = [
        "S1", "S1", "S2"
    ]

    question = QuizQuestion(**data)

    assert question.source_ids == [
        "S1", "S2"
    ]


def test_valid_quiz():

    quiz = QuizResult(
        status="success",
        title="PCA Quiz",
        questions=[sample_question()]
    )

    assert len(quiz.questions) == 1


def test_duplicate_questions_rejected():

    question = sample_question()

    with pytest.raises(ValidationError):

        QuizResult(
            status="success",
            title="PCA Quiz",
            questions=[
                question,
                deepcopy(question)
            ]
        )


def test_empty_successful_quiz_rejected():

    with pytest.raises(ValidationError):

        QuizResult(
            status="success",
            title="PCA Quiz",
            questions=[]
        )


def test_valid_insufficient_context():

    quiz = QuizResult(
        status="insufficient_context",
        title="",
        questions=[]
    )

    assert quiz.questions == []


def test_insufficient_context_with_questions():

    with pytest.raises(ValidationError):

        QuizResult(
            status="insufficient_context",
            title="",
            questions=[sample_question()]
        )


def test_quiz_maximum_question_limit():

    questions = []

    for index in range(11):

        question = sample_question()

        question["question"] = (
            f"Question {index}"
        )

        questions.append(question)

    with pytest.raises(ValidationError):

        QuizResult(
            status="success",
            title="Large Quiz",
            questions=questions
        )
