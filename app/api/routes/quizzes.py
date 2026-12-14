
import logging

from uuid import UUID

from fastapi import (
    APIRouter,
    HTTPException
)

from app.api.schemas import (
    QuizGenerateRequest,
    QuizGenerateResponse,
    QuizSubmitRequest,
    QuizEvaluationResponse
)

from app.api.services.quiz_service import (
    generate_quiz_for_workspace,
    submit_quiz_answers,
    InvalidQuizSubmissionError
)

from app.api.services.quiz_store import (
    QuizNotFoundError
)

from app.api.services.agent_service import (
    AgentExecutionError
)

from app.api.services.workspace_service import (
    WorkspaceNotFoundError
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api/v1/quizzes",
    tags=["Quizzes"]
)


@router.post(
    "/generate",
    response_model=QuizGenerateResponse
)
def generate_quiz(
    request: QuizGenerateRequest
):

    try:

        return generate_quiz_for_workspace(
            workspace_id=str(
                request.workspace_id
            ),

            topic=request.topic,

            num_questions=request.num_questions,

            difficulty=request.difficulty
        )

    except WorkspaceNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        ) from error

    except AgentExecutionError as error:

        logger.exception(
            "Quiz generation failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to generate the quiz."
        ) from error

    except Exception as error:

        logger.exception(
            "Unexpected quiz generation error."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to process the quiz request."
        ) from error


@router.post(
    "/{quiz_id}/submit",
    response_model=QuizEvaluationResponse
)
def submit_quiz(
    quiz_id: UUID,
    request: QuizSubmitRequest
):

    try:

        return submit_quiz_answers(
            quiz_id=str(quiz_id),
            answers=request.to_answer_dict()
        )

    except QuizNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        ) from error

    except InvalidQuizSubmissionError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:

        logger.exception(
            "Quiz evaluation failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to evaluate the quiz."
        ) from error
