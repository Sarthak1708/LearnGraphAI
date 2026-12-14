from fastapi import APIRouter

from app.api.schemas import (
    ApplicationInfo,
    HealthResponse
)


APP_NAME = "LearnGraph AI"
APP_VERSION = "0.1.0"


router = APIRouter(
    tags=["System"]
)


@router.get(
    "/",
    response_model=ApplicationInfo
)
def root():

    return ApplicationInfo(
        name=APP_NAME,
        version=APP_VERSION,
        description=(
            "Multi-Source Agentic RAG "
            "Learning Assistant"
        ),
        documentation="/docs"
    )


@router.get(
    "/health",
    response_model=HealthResponse
)
def health_check():

    return HealthResponse(
        status="healthy",
        service=APP_NAME,
        version=APP_VERSION
    )