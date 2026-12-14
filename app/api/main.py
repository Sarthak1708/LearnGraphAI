from fastapi import FastAPI

from app.api.routes.health import (
    router as health_router,
    APP_NAME,
    APP_VERSION
)

from app.api.routes.workspaces import (
    router as workspace_router
)

from app.api.routes.sources import (
    router as source_router
)

from app.api.routes.chat import (
    router as chat_router
)

from app.api.routes.quizzes import (
    router as quiz_router
)


def create_app() -> FastAPI:

    application = FastAPI(

        title=APP_NAME,

        description=(
            "LearnGraph AI is a multi-source "
            "Agentic RAG learning assistant "
            "supporting grounded question answering, "
            "study notes and interactive quizzes."
        ),

        version=APP_VERSION,

        docs_url="/docs",

        redoc_url="/redoc"
    )

    application.include_router(
        health_router
    )

    application.include_router(
        workspace_router
    )

    application.include_router(
        source_router
    )

    application.include_router(
        chat_router
    )

    application.include_router(
        quiz_router
    )

    return application


app = create_app()