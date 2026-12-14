from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from frontend.api_client import api, APIClientError
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

APP_PATH = PROJECT_ROOT / "frontend" / "app.py"

WORKSPACE_ID = "11111111-1111-4111-8111-111111111111"

SECOND_WORKSPACE_ID = "22222222-2222-4222-8222-222222222222"

QUIZ_ID = "33333333-3333-4333-8333-333333333333"


SAMPLE_SOURCES = [
    {
        "id": "source-1",
        "workspace_id": WORKSPACE_ID,
        "file_name": "machine_learning.pdf",
        "source_type": "pdf"
    }
]


SAMPLE_QUIZ = {
    "status": "success",
    "quiz_id": QUIZ_ID,
    "workspace_id": WORKSPACE_ID,
    "topic": "PCA",
    "title": "PCA Quiz",
    "difficulty": "moderate",
    "num_questions": 1,
    "questions": [
        {
            "question_number": 1,
            "question": "What is PCA used for?",
            "options": [
                "Dimensionality reduction",
                "Classification only",
                "Data duplication",
                "Database indexing"
            ]
        }
    ],
    "message": "Successfully generated 1 MCQ.",
    "metrics": {}
}


def dashboard_app(sources):

    from frontend.session import initialize_session
    from frontend.views.dashboard import render_dashboard

    import streamlit as st

    initialize_session()

    st.session_state.workspace_name = "Machine Learning"

    render_dashboard(sources)


def quiz_app(sources, active_quiz=None):

    import streamlit as st

    from frontend.session import initialize_session
    from frontend.views.quiz import render_quiz

    initialize_session()

    st.session_state.workspace_id = (
        "11111111-1111-4111-8111-111111111111"
    )

    st.session_state.workspace_name = "Machine Learning"

    if "test_quiz_initialized" not in st.session_state:

        st.session_state.active_quiz = active_quiz

        st.session_state.test_quiz_initialized = True

    render_quiz(sources)


def test_dashboard_empty_workspace():

    app = AppTest.from_function(
        dashboard_app,
        args=([],)
    ).run()

    assert not app.exception

    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert metrics["Learning sources"] == "0"

    assert metrics["Available slots"] == "5"


def test_dashboard_with_sources():

    app = AppTest.from_function(
        dashboard_app,
        args=(SAMPLE_SOURCES,)
    ).run()

    assert not app.exception

    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert metrics["Learning sources"] == "1"

    assert metrics["Available slots"] == "4"


def test_dashboard_unavailable_sources():

    app = AppTest.from_function(
        dashboard_app,
        args=(None,)
    ).run()

    assert not app.exception

    assert any(
        "Unable to retrieve" in warning.value
        for warning in app.warning
    )


def test_dashboard_navigation():

    app = AppTest.from_function(
        dashboard_app,
        args=([],)
    ).run()

    app.button(
        key="dashboard_quiz"
    ).click().run()

    assert not app.exception

    assert app.session_state["current_page"] == "Quiz Studio"


def test_quiz_empty_workspace():

    app = AppTest.from_function(
        quiz_app,
        args=([],)
    ).run()

    assert not app.exception

    assert any(
        "no learning materials" in warning.value
        for warning in app.warning
    )


def test_quiz_generation_form():

    app = AppTest.from_function(
        quiz_app,
        args=(SAMPLE_SOURCES,)
    ).run()

    assert not app.exception

    assert app.text_area[0].label == "Quiz topic"

    assert app.slider[0].value == 5

    assert app.selectbox[0].value == "moderate"


def test_quiz_empty_topic_validation():

    app = AppTest.from_function(
        quiz_app,
        args=(SAMPLE_SOURCES,)
    ).run()

    with patch.object(api, "generate_quiz") as generate:

        button = next(
            button
            for button in app.button
            if button.label == "Generate quiz"
        )

        button.click().run()

        generate.assert_not_called()

    assert not app.exception

    assert any(
        "Please enter a quiz topic" in warning.value
        for warning in app.warning
    )


def test_quiz_answer_selection():

    app = AppTest.from_function(
        quiz_app,
        args=(SAMPLE_SOURCES, SAMPLE_QUIZ)
    ).run()

    assert not app.exception

    app.radio[0].set_value(0).run()

    assert not app.exception

    assert app.session_state["quiz_answers"] == {1: 0}

    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert metrics["Answered"] == "1"


def test_quiz_reset_answers():

    app = AppTest.from_function(
        quiz_app,
        args=(SAMPLE_SOURCES, SAMPLE_QUIZ)
    ).run()

    app.radio[0].set_value(0).run()

    button = next(
        button
        for button in app.button
        if button.label == "Reset answers"
    )

    button.click().run()

    assert not app.exception

    assert app.session_state["quiz_answers"] == {}


def test_quiz_discard():

    app = AppTest.from_function(
        quiz_app,
        args=(SAMPLE_SOURCES, SAMPLE_QUIZ)
    ).run()

    button = next(
        button
        for button in app.button
        if button.label == "Discard quiz"
    )

    button.click().run()

    assert not app.exception

    assert app.session_state["active_quiz"] is None

    assert app.session_state["quiz_answers"] == {}


def test_application_backend_disconnected():

    with patch.object(
        api,
        "health",
        side_effect=APIClientError(
            "Backend unavailable"
        )
    ):

        app = AppTest.from_file(
            APP_PATH
        ).run()

    assert not app.exception

    assert any(
        "FastAPI backend is not available" in error.value
        for error in app.error
    )


def test_application_no_workspaces():

    with (
        patch.object(
            api,
            "health",
            return_value={
                "status": "healthy",
                "version": "0.1.0"
            }
        ),
        patch.object(
            api,
            "list_workspaces",
            return_value=[]
        )
    ):

        app = AppTest.from_file(
            APP_PATH
        ).run()

    assert not app.exception

    assert any(
        "Select or create a workspace" in info.value
        for info in app.info
    )


def test_application_dashboard():

    with (
        patch.object(
            api,
            "health",
            return_value={
                "status": "healthy",
                "version": "0.1.0"
            }
        ),
        patch.object(
            api,
            "list_workspaces",
            return_value=[
                {
                    "id": WORKSPACE_ID,
                    "name": "Machine Learning"
                }
            ]
        ),
        patch.object(
            api,
            "list_sources",
            return_value=SAMPLE_SOURCES
        )
    ):

        app = AppTest.from_file(
            APP_PATH
        ).run()

    assert not app.exception

    assert app.session_state["workspace_id"] == WORKSPACE_ID

    assert any(
        header.value == "Learning overview"
        for header in app.header
    )