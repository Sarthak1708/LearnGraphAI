import logging

from uuid import UUID

from fastapi import (
    APIRouter,
    HTTPException,
    status
)

from app.api.schemas import (
    WorkspaceCreateRequest,
    WorkspaceResponse,
    SourceResponse
)

from app.api.services.workspace_service import (
    list_workspaces,
    create_workspace,
    list_workspace_sources,
    WorkspaceNotFoundError,
    DuplicateWorkspaceError
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api/v1/workspaces",
    tags=["Workspaces"]
)


@router.get(
    "",
    response_model=list[WorkspaceResponse]
)
def get_workspaces():

    try:

        return list_workspaces()

    except Exception:

        logger.exception(
            "Failed to retrieve workspaces."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve workspaces."
        )


@router.post(
    "",
    response_model=WorkspaceResponse,
    status_code=status.HTTP_201_CREATED
)
def add_workspace(
    request: WorkspaceCreateRequest
):

    try:

        return create_workspace(
            name=request.name
        )

    except DuplicateWorkspaceError as error:

        raise HTTPException(
            status_code=409,
            detail=str(error)
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        logger.exception(
            "Failed to create workspace."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to create workspace."
        )


@router.get(
    "/{workspace_id}/sources",
    response_model=list[SourceResponse]
)
def get_workspace_sources(
    workspace_id: UUID
):

    try:

        return list_workspace_sources(
            workspace_id=str(workspace_id)
        )

    except WorkspaceNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception:

        logger.exception(
            "Failed to retrieve workspace sources."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve workspace sources."
        )