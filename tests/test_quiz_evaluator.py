
import pytest

from copy import deepcopy

from app.learning.quiz_schema import QuizResult

from app.learning.quiz_evaluator import (
    evaluate_quiz,
    validate_submission
)


@pytest.fixture
def sample_quiz():

    return QuizResult(
        status="success",

        title="Machine Learning Quiz",

        questions=[
            {
                "question": "What is PCA used for?",

                "options": [
                    "Dimensionality reduction",
                    "Classification",
                    "Clustering",
                    "Data augmentation"
                ],

                "correct_answer": 0,

                "explanation": (
                    "PCA reduces dimensionality."
                ),

                "source_ids": ["S1"]
            },
            {
                "question": "What is overfitting?",

                "options": [
                    "Low training accuracy",
                    "Learning training noise",
                    "Reducing model complexity",
                    "Removing all features"
                ],

                "correct_answer": 1,

                "explanation": (
                    "Overfitting occurs when a model "
                    "learns training-specific noise."
                ),

                "source_ids": ["S2"]
            },
            {
                "question": "What does gradient descent minimize?",

                "options": [
                    "Number of samples",
                    "Number of classes",
                    "Loss function",
                    "Number of features"
                ],

                "correct_answer": 2,

                "explanation": (
                    "Gradient descent updates parameters "
                    "to minimize a loss function."
                ),

                "source_ids": ["S3"]
            }
        ]
    )


# Test all correct answers

def test_all_correct(sample_quiz):

    result = evaluate_quiz(
        sample_quiz,
        {1: 0, 2: 1, 3: 2}
    )

    assert result["score"] == 3

    assert result["correct_answers"] == 3

    assert result["incorrect_answers"] == 0

    assert result["unanswered_questions"] == 0

    assert result["percentage"] == 100.0


# Test all incorrect answers

def test_all_incorrect(sample_quiz):

    result = evaluate_quiz(
        sample_quiz,
        {1: 1, 2: 2, 3: 3}
    )

    assert result["score"] == 0

    assert result["incorrect_answers"] == 3

    assert result["percentage"] == 0.0


# Test all unanswered questions

def test_all_unanswered(sample_quiz):

    result = evaluate_quiz(
        sample_quiz,
        {}
    )

    assert result["score"] == 0

    assert result["unanswered_questions"] == 3

    assert result["attempted_questions"] == 0

    assert result["percentage"] == 0.0


# Test mixed submission

def test_mixed_answers(sample_quiz):

    result = evaluate_quiz(
        sample_quiz,
        {1: 0, 2: 3}
    )

    assert result["correct_answers"] == 1

    assert result["incorrect_answers"] == 1

    assert result["unanswered_questions"] == 1

    assert result["attempted_questions"] == 2

    assert result["percentage"] == 33.33


# Test percentage rounding

def test_percentage_rounding(sample_quiz):

    result = evaluate_quiz(
        sample_quiz,
        {1: 0, 2: 1}
    )

    assert result["percentage"] == 66.67


# Test maximum score

def test_max_score(sample_quiz):

    result = evaluate_quiz(
        sample_quiz,
        {}
    )

    assert result["max_score"] == 3

    assert result["total_questions"] == 3


# Test individual question results

def test_question_results(sample_quiz):

    result = evaluate_quiz(
        sample_quiz,
        {1: 0, 2: 3}
    )

    questions = result["question_results"]

    assert len(questions) == 3

    assert questions[0]["status"] == "correct"

    assert questions[1]["status"] == "incorrect"

    assert questions[2]["status"] == "unanswered"

    assert questions[0]["is_correct"] is True

    assert questions[1]["is_correct"] is False

    assert questions[2]["selected_answer"] is None


# Test explanation preservation

def test_explanations_preserved(sample_quiz):

    result = evaluate_quiz(
        sample_quiz,
        {}
    )

    assert (
        result["question_results"][0]["explanation"]
        == sample_quiz.questions[0].explanation
    )


# Test source identifier preservation

def test_sources_preserved(sample_quiz):

    result = evaluate_quiz(
        sample_quiz,
        {}
    )

    assert (
        result["question_results"][0]["source_ids"]
        == ["S1"]
    )


# Test dictionary input

def test_dictionary_quiz(sample_quiz):

    result = evaluate_quiz(
        sample_quiz.model_dump(),
        {1: 0}
    )

    assert result["score"] == 1

    assert result["status"] == "success"


# Test invalid question numbers

@pytest.mark.parametrize(
    "question_number",
    [0, -1, 4, 100]
)
def test_invalid_question_number(
    sample_quiz,
    question_number
):

    with pytest.raises(ValueError):

        evaluate_quiz(
            sample_quiz,
            {question_number: 0}
        )


# Test invalid answer indices

@pytest.mark.parametrize(
    "answer",
    [-1, 4, 10]
)
def test_invalid_answer_index(
    sample_quiz,
    answer
):

    with pytest.raises(ValueError):

        evaluate_quiz(
            sample_quiz,
            {1: answer}
        )


# Test invalid answer types

@pytest.mark.parametrize(
    "answer",
    ["A", "0", 1.5, True, None]
)
def test_invalid_answer_type(
    sample_quiz,
    answer
):

    with pytest.raises(ValueError):

        evaluate_quiz(
            sample_quiz,
            {1: answer}
        )


# Test invalid question number types

@pytest.mark.parametrize(
    "question_number",
    ["1", 1.5, True]
)
def test_invalid_question_number_type(
    sample_quiz,
    question_number
):

    with pytest.raises(ValueError):

        evaluate_quiz(
            sample_quiz,
            {question_number: 0}
        )


# Test invalid submission type

def test_invalid_submission_type(sample_quiz):

    with pytest.raises(ValueError):

        evaluate_quiz(
            sample_quiz,
            [0, 1, 2]
        )


# Test insufficient context quiz

def test_insufficient_context_quiz():

    quiz = QuizResult(
        status="insufficient_context",
        title="",
        questions=[]
    )

    with pytest.raises(ValueError):

        evaluate_quiz(
            quiz,
            {}
        )


# Test valid submission

def test_valid_submission():

    validate_submission(
        {1: 0, 2: 1, 3: 3},
        total_questions=3
    )


# Test deterministic scoring

def test_deterministic_scoring(sample_quiz):

    answers = {1: 0, 2: 1}

    first_result = evaluate_quiz(
        sample_quiz,
        answers
    )

    second_result = evaluate_quiz(
        sample_quiz,
        answers
    )

    assert first_result == second_result


# Test original quiz is not modified

def test_quiz_not_modified(sample_quiz):

    original_quiz = deepcopy(
        sample_quiz.model_dump()
    )

    evaluate_quiz(
        sample_quiz,
        {1: 0, 2: 1}
    )

    assert (
        sample_quiz.model_dump()
        == original_quiz
    )
