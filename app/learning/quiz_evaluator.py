
from app.learning.quiz_schema import QuizResult


def validate_submission(
    answers: dict[int, int],
    total_questions: int
) -> None:

    # Validate submission type

    if not isinstance(answers, dict):

        raise ValueError(
            "Answers must be provided as a dictionary."
        )

    # Validate each submitted answer

    for question_number, selected_answer in answers.items():

        if type(question_number) is not int:

            raise ValueError(
                "Question numbers must be integers."
            )

        if not 1 <= question_number <= total_questions:

            raise ValueError(
                f"Invalid question number: "
                f"{question_number}"
            )

        if type(selected_answer) is not int:

            raise ValueError(
                "Selected answers must be integers."
            )

        if not 0 <= selected_answer <= 3:

            raise ValueError(
                f"Invalid answer index for "
                f"question {question_number}."
            )


def evaluate_quiz(
    quiz: QuizResult | dict,
    answers: dict[int, int]
) -> dict:

    # Convert dictionary into validated QuizResult

    if isinstance(quiz, dict):

        quiz = QuizResult.model_validate(quiz)

    if not isinstance(quiz, QuizResult):

        raise ValueError(
            "Invalid quiz object."
        )

    # Only successful quizzes can be evaluated

    if quiz.status != "success":

        raise ValueError(
            "Only successfully generated quizzes "
            "can be evaluated."
        )

    total_questions = len(quiz.questions)

    if total_questions == 0:

        raise ValueError(
            "Quiz cannot be empty."
        )

    # Validate submitted answers

    validate_submission(
        answers,
        total_questions
    )

    correct_count = 0

    incorrect_count = 0

    unanswered_count = 0

    question_results = []

    # Evaluate each question

    for question_number, question in enumerate(
        quiz.questions,
        start=1
    ):

        selected_answer = answers.get(
            question_number
        )

        correct_answer = question.correct_answer

        # Check unanswered questions

        if selected_answer is None:

            status = "unanswered"

            unanswered_count += 1

        # Check correct answers

        elif selected_answer == correct_answer:

            status = "correct"

            correct_count += 1

        # Handle incorrect answers

        else:

            status = "incorrect"

            incorrect_count += 1

        # Store individual question result

        question_results.append(
            {
                "question_number": question_number,

                "question": question.question,

                "options": list(question.options),

                "selected_answer": selected_answer,

                "correct_answer": correct_answer,

                "status": status,

                "is_correct": status == "correct",

                "explanation": question.explanation,

                "source_ids": list(question.source_ids)
            }
        )

    # Calculate attempted questions

    attempted_questions = (
        correct_count + incorrect_count
    )

    # Calculate percentage

    percentage = round(
        (correct_count / total_questions) * 100,
        2
    )

    # Return complete evaluation

    return {
        "status": "success",

        "title": quiz.title,

        "total_questions": total_questions,

        "attempted_questions": attempted_questions,

        "correct_answers": correct_count,

        "incorrect_answers": incorrect_count,

        "unanswered_questions": unanswered_count,

        "score": correct_count,

        "max_score": total_questions,

        "percentage": percentage,

        "question_results": question_results
    }
