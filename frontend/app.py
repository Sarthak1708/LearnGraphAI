import streamlit as st

from frontend.session import initialize_session

from frontend.styles import (
    apply_global_styles,
    render_app_header
)

from frontend.components.sidebar import render_sidebar

from frontend.views.dashboard import render_dashboard
from frontend.views.sources import render_sources
from frontend.views.assistant import render_assistant
from frontend.views.quiz import render_quiz


st.set_page_config(
    page_title="LearnGraph AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


initialize_session()

apply_global_styles()


def main():

    (
        page,
        connected,
        workspace_available,
        sources
    ) = render_sidebar()

    render_app_header()

    st.divider()

    if not connected:

        st.error(
            "The FastAPI backend is not available."
        )

        st.markdown("Start the backend using:")

        st.code(
            "python -m uvicorn app.api.main:app "
            "--host 127.0.0.1 --port 8000",
            language="powershell"
        )

        if st.button("Reconnect"):

            st.rerun()

        return

    if not workspace_available:

        st.info(
            "Select or create a workspace "
            "using the sidebar to begin."
        )

        return

    if page == "Overview":

        render_dashboard(sources)

    elif page == "Sources":

        render_sources(sources)

    elif page == "AI Assistant":

        render_assistant(sources)

    elif page == "Quiz Studio":

        render_quiz(sources)


if __name__ == "__main__":

    main()