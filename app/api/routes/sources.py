
import logging

from uuid import UUID

from fastapi import (
    APIRouter,
    HTTPException,
    UploadFile,
    File,
    Form,
    status
)

from app.api.schemas import (
    YouTubeIngestionRequest,
    IngestionResponse
)

from app.api.services.workspace_service import (
    WorkspaceNotFoundError
)

from app.api.services.ingestion_service import (
    ingest_uploaded_file,
    ingest_youtube_source,
    UnsupportedFileTypeError,
    FileTooLargeError,
    DuplicateSourceError,
    SourceLimitError,
    IngestionBusyError
)

from app.ingestion.youtube_loader import (
    YouTubeIngestionError
)


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api/v1/sources",
    tags=["Sources"]
)


def handle_ingestion_error(
    error: Exception
) -> HTTPException:

    if isinstance(
        error,
        WorkspaceNotFoundError
    ):

        return HTTPException(
            status_code=404,
            detail=str(error)
        )

    if isinstance(
        error,
        UnsupportedFileTypeError
    ):

        return HTTPException(
            status_code=415,
            detail=str(error)
        )

    if isinstance(
        error,
        FileTooLargeError
    ):

        return HTTPException(
            status_code=413,
            detail=str(error)
        )

    if isinstance(
        error,
        (
            DuplicateSourceError,
            SourceLimitError
        )
    ):

        return HTTPException(
            status_code=409,
            detail=str(error)
        )

    if isinstance(
        error,
        IngestionBusyError
    ):

        return HTTPException(
            status_code=503,
            detail=str(error)
        )

    if isinstance(
        error,
        YouTubeIngestionError
    ):

        return HTTPException(
            status_code=502,
            detail=str(error)
        )

    if isinstance(
        error,
        ValueError
    ):

        logger.warning(
            "Invalid ingestion input: %s",
            type(error).__name__
        )

        return HTTPException(
            status_code=400,
            detail=(
                "Invalid source or source content. "
                "Check the file, URL and supported limits."
            )
        )

    logger.exception(
        "Unexpected ingestion failure."
    )

    return HTTPException(
        status_code=500,
        detail="Unable to ingest the source."
    )


@router.post(
    "/upload",
    response_model=IngestionResponse,
    status_code=status.HTTP_201_CREATED
)
def upload_source(
    workspace_id: UUID = Form(...),
    file: UploadFile = File(...)
):

    try:

        return ingest_uploaded_file(
            workspace_id=str(workspace_id),
            file_name=file.filename or "",
            file=file.file
        )

    except Exception as error:

        raise handle_ingestion_error(
            error
        ) from error

    finally:

        file.file.close()


@router.post(
    "/youtube",
    response_model=IngestionResponse,
    status_code=status.HTTP_201_CREATED
)
def upload_youtube(
    request: YouTubeIngestionRequest
):

    try:

        return ingest_youtube_source(
            workspace_id=str(
                request.workspace_id
            ),
            url=request.url
        )

    except Exception as error:

        raise handle_ingestion_error(
            error
        ) from error
