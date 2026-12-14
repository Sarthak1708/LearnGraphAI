import streamlit as st

from frontend.api_client import api, APIClientError

from frontend.session import (
    select_workspace,
    clear_workspace
)


PAGES = [
    "Overview",
    "Sources",
    "AI Assistant",
    "Quiz Studio"
]


PAGE_LABELS = {
    "Overview": "Overview",
    "Sources": "Learning Sources",
    "AI Assistant": "AI Assistant",
    "Quiz Studio": "Quiz Studio"
}


def render_backend_status():

    try:

        health = api.health()

        if health.get("status") == "healthy":

            st.success("Backend connected")

            st.caption(
                f"API version: {health.get('version')}"
            )

            return True

        st.warning("Backend status is unknown")

        return False

    except APIClientError as error:

        st.error("Backend disconnected")

        st.caption(str(error))

        return False


def render_workspace_creator():

    with st.expander("+ Create workspace"):

        with st.form(
            "create_workspace_form",
            clear_on_submit=True
        ):

            name = st.text_input(
                "Workspace name",
                placeholder="e.g. Deep Learning",
                max_chars=100
            )

            submitted = st.form_submit_button(
                "Create workspace",
                use_container_width=True
            )

        if not submitted:
            return

        name = name.strip()

        if not name:

            st.warning("Please enter a workspace name.")

            return

        try:

            with st.spinner("Creating workspace..."):

                workspace = api.create_workspace(name)

            select_workspace(
                workspace_id=workspace["id"],
                workspace_name=workspace["name"]
            )

            st.session_state.workspace_selector = (
                workspace["id"]
            )

            st.session_state.workspace_message = (
                f"Workspace '{workspace['name']}' "
                "created successfully."
            )

            st.rerun()

        except APIClientError as error:

            st.error(str(error))


def render_workspace_selector():

    try:

        workspaces = api.list_workspaces()

    except APIClientError as error:

        st.error(str(error))

        return False

    message = st.session_state.pop(
        "workspace_message",
        None
    )

    if message:

        st.success(message)

    render_workspace_creator()

    if not workspaces:

        clear_workspace()

        st.info("Create your first workspace.")

        return False

    workspace_map = {
        workspace["id"]: workspace["name"]
        for workspace in workspaces
    }

    workspace_ids = list(workspace_map.keys())

    current_id = st.session_state.workspace_id

    if current_id not in workspace_ids:

        current_id = workspace_ids[0]

    widget_id = st.session_state.get(
        "workspace_selector"
    )

    if widget_id not in workspace_ids:

        st.session_state.workspace_selector = current_id

    selected_id = st.selectbox(
        "Active workspace",
        options=workspace_ids,
        format_func=lambda value: workspace_map[value],
        key="workspace_selector"
    )

    select_workspace(
        workspace_id=selected_id,
        workspace_name=workspace_map[selected_id]
    )

    return True


def render_source_capacity(sources):

    if sources is None:

        st.caption("Source capacity unavailable.")

        return

    count = len(sources)

    max_sources = 5

    st.caption(
        f"Learning sources: {count}/{max_sources}"
    )

    st.progress(
        min(count / max_sources, 1.0)
    )

    if count >= max_sources:

        st.caption("Workspace capacity reached.")

    else:

        st.caption(
            f"{max_sources - count} source slots available."
        )


def render_retrieval_settings():

    with st.expander("Retrieval settings"):

        labels = {
            "dense": "Dense - Semantic search",
            "hybrid": "Hybrid - Dense + Keyword",
            "advanced": "Advanced - Hybrid + Reranking"
        }

        st.selectbox(
            "Retrieval mode",
            options=list(labels.keys()),
            format_func=lambda mode: labels[mode],
            key="retrieval_mode"
        )

        st.slider(
            "Retrieved chunks",
            min_value=1,
            max_value=20,
            key="top_k"
        )

        st.caption(
            "These settings apply to the AI Assistant."
        )

        st.caption(
            "Quizzes use advanced retrieval "
            "with five chunks."
        )


def render_sidebar():

    sources = None

    with st.sidebar:

        st.header("LearnGraph AI")

        st.caption("Intelligent learning workspace")

        connected = render_backend_status()

        st.divider()

        st.subheader("Workspace")

        workspace_available = False

        if connected:

            workspace_available = (
                render_workspace_selector()
            )

        else:

            st.info(
                "Connect the backend to access workspaces."
            )

        if workspace_available:

            try:

                sources = api.list_sources(
                    st.session_state.workspace_id
                )

            except APIClientError as error:

                st.error(str(error))

            render_source_capacity(sources)

        st.divider()

        st.subheader("Navigation")

        page = st.radio(
            "Select a page",
            options=PAGES,
            format_func=lambda value: PAGE_LABELS[value],
            key="current_page",
            label_visibility="collapsed"
        )

        st.divider()

        render_retrieval_settings()

        st.divider()

        st.caption("LearnGraph AI | v0.1.0")

        st.caption(
            "LangGraph | FastAPI | Supabase"
        )

    return (
        page,
        connected,
        workspace_available,
        sources
    )