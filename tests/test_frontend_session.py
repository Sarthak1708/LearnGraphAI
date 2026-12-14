from unittest.mock import patch

import pytest

from frontend import session


class FakeSessionState(dict):

    def __getattr__(self, name):

        try:

            return self[name]

        except KeyError as error:

            raise AttributeError(name) from error

    def __setattr__(self, name, value):

        self[name] = value


@pytest.fixture
def state():

    fake_state = FakeSessionState()

    with patch.object(
        session.st,
        "session_state",
        fake_state
    ):

        session.initialize_session()

        yield fake_state


def test_default_workspace(state):

    assert state.workspace_id is None

    assert state.workspace_name is None


def test_default_navigation(state):

    assert state.current_page == "Overview"


def test_default_retrieval_settings(state):

    assert state.retrieval_mode == "advanced"

    assert state.top_k == 5


def test_default_chat_history(state):

    assert state.chat_history == []


def test_default_notes_state(state):

    assert state.notes_result is None


def test_default_quiz_state(state):

    assert state.active_quiz is None

    assert state.quiz_answers == {}

    assert state.quiz_result is None


def test_initialization_preserves_existing_values(state):

    state.current_page = "Sources"

    state.top_k = 10

    session.initialize_session()

    assert state.current_page == "Sources"

    assert state.top_k == 10


def test_select_workspace(state):

    session.select_workspace(
        "workspace-1",
        "Machine Learning"
    )

    assert state.workspace_id == "workspace-1"

    assert state.workspace_name == "Machine Learning"


def test_same_workspace_preserves_chat(state):

    session.select_workspace(
        "workspace-1",
        "Machine Learning"
    )

    state.chat_history = [
        {"role": "user", "content": "Explain PCA"}
    ]

    session.select_workspace(
        "workspace-1",
        "Machine Learning"
    )

    assert len(state.chat_history) == 1


def test_workspace_switch_clears_chat(state):

    session.select_workspace(
        "workspace-1",
        "Machine Learning"
    )

    state.chat_history = [
        {"role": "user", "content": "Explain PCA"}
    ]

    session.select_workspace(
        "workspace-2",
        "Deep Learning"
    )

    assert state.chat_history == []


def test_workspace_switch_clears_notes(state):

    session.select_workspace(
        "workspace-1",
        "Machine Learning"
    )

    state.notes_result = {"answer": "PCA notes"}

    session.select_workspace(
        "workspace-2",
        "Deep Learning"
    )

    assert state.notes_result is None


def test_workspace_switch_clears_quiz(state):

    session.select_workspace(
        "workspace-1",
        "Machine Learning"
    )

    state.active_quiz = {"quiz_id": "quiz-1"}

    state.quiz_answers = {1: 2}

    state.quiz_result = {"score": 1}

    session.select_workspace(
        "workspace-2",
        "Deep Learning"
    )

    assert state.active_quiz is None

    assert state.quiz_answers == {}

    assert state.quiz_result is None


def test_workspace_switch_preserves_retrieval_settings(state):

    state.retrieval_mode = "hybrid"

    state.top_k = 8

    session.select_workspace(
        "workspace-1",
        "Machine Learning"
    )

    assert state.retrieval_mode == "hybrid"

    assert state.top_k == 8


def test_clear_workspace(state):

    session.select_workspace(
        "workspace-1",
        "Machine Learning"
    )

    state.chat_history = ["message"]

    state.notes_result = {"answer": "notes"}

    state.active_quiz = {"quiz_id": "quiz-1"}

    session.clear_workspace()

    assert state.workspace_id is None

    assert state.workspace_name is None

    assert state.chat_history == []

    assert state.notes_result is None

    assert state.active_quiz is None


def test_clear_quiz(state):

    state.active_quiz = {"quiz_id": "quiz-1"}

    state.quiz_answers = {1: 2}

    state.quiz_result = {"score": 1}

    session.clear_quiz()

    assert state.active_quiz is None

    assert state.quiz_answers == {}

    assert state.quiz_result is None


def test_clear_quiz_preserves_chat(state):

    state.chat_history = ["existing message"]

    session.clear_quiz()

    assert state.chat_history == ["existing message"]


@pytest.mark.parametrize(
    "page",
    [
        "Overview",
        "Sources",
        "AI Assistant",
        "Quiz Studio"
    ]
)
def test_navigation(state, page):

    session.navigate_to(page)

    assert state.current_page == page