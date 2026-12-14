import streamlit as st


def initialize_session():

    defaults = {
        "workspace_id": None,
        "workspace_name": None,
        "current_page": "Overview",
        "retrieval_mode": "advanced",
        "top_k": 5,
        "chat_history": [],
        "notes_result": None,
        "active_quiz": None,
        "quiz_answers": {},
        "quiz_result": None,
        "workspace_message": None
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value


def reset_learning_state():

    st.session_state.chat_history = []

    st.session_state.notes_result = None

    clear_quiz()


def select_workspace(
    workspace_id: str,
    workspace_name: str
):

    if st.session_state.workspace_id != workspace_id:

        reset_learning_state()

    st.session_state.workspace_id = workspace_id

    st.session_state.workspace_name = workspace_name


def clear_workspace():

    reset_learning_state()

    st.session_state.workspace_id = None

    st.session_state.workspace_name = None


def clear_quiz():

    st.session_state.active_quiz = None

    st.session_state.quiz_answers = {}

    st.session_state.quiz_result = None


def navigate_to(page: str):

    st.session_state.current_page = page