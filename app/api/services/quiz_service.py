
from time import perf_counter

from app.api.services.agent_service import (
    run_agent,
    build_chat_response,
    format_sources,
    AgentExecutionError
)

from app.api.services.quiz_store import (
    quiz_store
)

from app.learning.quiz_schema import (
    QuizResult
)

from app.learning.quiz_evaluator import (
    evaluate_quiz
)


class InvalidQuizSubmissionError(Exception):
    pass


def build_quiz_prompt(
    topic: str,
    num_questions: int,
    difficulty: str
) -> str:

    return (
        f"Generate {num_questions} MCQs "
        f"on the following topic: {topic}. "
        f"Difficulty level: {difficulty}. "
        "Use only the uploaded learning sources."
    )


def format_public_questions(
    quiz: QuizResult
) -> list[dict]:

    public_questions = []

    for number, question in enumerate(
        quiz.questions,
        start=1
    ):

        public_questions.append({

            "question_number": number,

            "question": question.question,

            "options": list(
                question.options
            )
        })

    return public_questions


def generate_quiz_for_workspace(
    workspace_id: str,
    topic: str,
    num_questions: int = 5,
    difficulty: str = "moderate"
) -> dict:

    # Step 1: Construct the quiz request

    prompt = build_quiz_prompt(
        topic=topic,
        num_questions=num_questions,
        difficulty=difficulty
    )

    # Step 2: Execute existing LangGraph workflow

    result, total_time = run_agent(
        workspace_id=workspace_id,
        question=prompt,
        retrieval_mode="advanced",
        top_k=5
    )

    if result["intent"] != "quiz":

        raise AgentExecutionError(
            "The agent did not identify a quiz request."
        )

    # Step 3: Extract performance metrics

    metrics = build_chat_response(
        state=result,
        total_time=total_time
    )["metrics"]

    # Step 4: Handle insufficient context

    if result["status"] == "insufficient_context":

        return {

            "status": "insufficient_context",

            "quiz_id": None,

            "workspace_id": workspace_id,

            "topic": topic,

            "title": "",

            "difficulty": difficulty,

            "num_questions": 0,

            "questions": [],

            "message": (
                "The uploaded sources do not contain "
                "sufficient information to generate "
                "the requested quiz."
            ),

            "metrics": metrics
        }

    # Step 5: Handle agent failures

    if result["status"] != "success":

        raise AgentExecutionError(
            "Quiz generation failed."
        )

    if not result.get("quiz"):

        raise AgentExecutionError(
            "No quiz was returned by the agent."
        )

    # Step 6: Validate structured quiz

    try:

        quiz = QuizResult.model_validate(
            result["quiz"]
        )

    except ValueError as error:

        raise AgentExecutionError(
            "Invalid generated quiz."
        ) from error

    if quiz.status != "success":

        raise AgentExecutionError(
            "Generated quiz has an invalid status."
        )

    if len(quiz.questions) != num_questions:

        raise AgentExecutionError(
            "Generated question count does not match."
        )

    # Step 7: Verify referenced source identifiers

    sources = format_sources(
        result["sources"]
    )

    available_source_ids = {
        source["source_id"]
        for source in sources
    }

    for question in quiz.questions:

        if not set(
            question.source_ids
        ).issubset(available_source_ids):

            raise AgentExecutionError(
                "Quiz contains invalid source references."
            )

    # Step 8: Store complete quiz on the server

    quiz_id = quiz_store.save(
        quiz=quiz.model_dump(),
        workspace_id=workspace_id,
        sources=sources
    )

    # Step 9: Return only public question information

    return {

        "status": "success",

        "quiz_id": quiz_id,

        "workspace_id": workspace_id,

        "topic": topic,

        "title": quiz.title,

        "difficulty": difficulty,

        "num_questions": len(
            quiz.questions
        ),

        "questions": format_public_questions(
            quiz
        ),

        "message": (
            f"Successfully generated "
            f"{num_questions} MCQs."
        ),

        "metrics": metrics
    }


def submit_quiz_answers(
    quiz_id: str,
    answers: dict[int, int]
) -> dict:

    # Step 1: Retrieve original server-side quiz

    record = quiz_store.get(
        quiz_id
    )

    # Step 2: Evaluate submitted answers

    start_time = perf_counter()

    try:

        result = evaluate_quiz(
            quiz=record["quiz"],
            answers=answers
        )

    except ValueError as error:

        raise InvalidQuizSubmissionError(
            str(error)
        ) from error

    elapsed = (
        perf_counter() - start_time
    )

    # Step 3: Attach source references and timing

    return {

        **result,

        "quiz_id": quiz_id,

        "sources": record["sources"],

        "evaluation_time": round(
            elapsed, 6
        )
    }
