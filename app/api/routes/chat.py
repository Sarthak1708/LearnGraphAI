import logging

from fastapi import (
    APIRouter,
    HTTPException
)

from app.api.schemas import (
    ChatRequest,
    ChatResponse
)

from app.api.services.agent_service import (
    process_chat,
    AgentExecutionError,
    QuizEndpointRequiredError
)

from app.api.services.workspace_service import (
    WorkspaceNotFoundError
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api/v1",
    tags=["Chat"]
)


@router.post(
    "/chat",
    response_model=ChatResponse
)
def chat(
    request: ChatRequest
):

    try:

        return process_chat(
            workspace_id=str(
                request.workspace_id
            ),

            question=request.question,

            retrieval_mode=request.retrieval_mode,

            top_k=request.top_k
        )

    except WorkspaceNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        ) from error

    except QuizEndpointRequiredError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except AgentExecutionError as error:

        logger.exception(
            "Agent execution failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to complete the request."
        ) from error

    except Exception as error:

        logger.exception(
            "Unexpected chat API failure."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to process the request."
        ) from error