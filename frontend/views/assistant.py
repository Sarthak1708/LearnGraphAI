
import streamlit as st

from frontend.api_client import (
    api,
    APIClientError
)

from frontend.components.citations import (
    render_citations,
    format_citations_markdown
)

from frontend.components.metrics import (
    render_agent_metrics,
    render_execution_trace
)


MAX_CHAT_HISTORY = 20


def request_agent(question):

    return api.chat(

        workspace_id=(
            st.session_state.workspace_id
        ),

        question=question,

        retrieval_mode=(
            st.session_state.retrieval_mode
        ),

        top_k=(
            st.session_state.top_k
        )
    )


def render_agent_response(result):

    status = result.get("status")

    answer = result.get(
        "answer",
        "No response was returned."
    )

    if status == "success":

        st.markdown(answer)

    elif status == "insufficient_context":

        st.warning(answer)

    elif status == "unsupported":

        st.info(answer)

    else:

        st.error(answer)

    render_citations(
        result.get("sources", [])
    )

    render_agent_metrics(
        result.get("metrics")
    )

    render_execution_trace(

        execution_trace=result.get(
            "execution_trace",
            []
        ),

        search_query=result.get(
            "search_query"
        ),

        retrieval_mode=result.get(
            "retrieval_mode"
        ),

        context_sufficient=result.get(
            "context_sufficient"
        ),

        intent=result.get(
            "intent"
        )
    )


def append_chat_message(message):

    st.session_state.chat_history.append(
        message
    )

    # Keep at most 20 complete exchanges.

    max_messages = MAX_CHAT_HISTORY * 2

    st.session_state.chat_history = (
        st.session_state.chat_history[
            -max_messages:
        ]
    )


def render_chat_history():

    for message in (
        st.session_state.chat_history
    ):

        with st.chat_message(
            message["role"]
        ):

            if message["role"] == "user":

                st.text(
                    message["content"]
                )

            elif "result" in message:

                render_agent_response(
                    message["result"]
                )

            else:

                st.error(
                    message.get(
                        "content",
                        "Unable to complete request."
                    )
                )


def clear_chat_history():

    st.session_state.chat_history = []


def render_chat():

    col1, col2 = st.columns([4, 1])

    with col1:

        st.subheader("Ask your sources")

    with col2:

        st.button(

            "Clear chat",

            key="clear_chat_history",

            on_click=clear_chat_history,

            disabled=not bool(
                st.session_state.chat_history
            ),

            use_container_width=True
        )

    st.caption(
        "Ask questions based on the learning "
        "materials in your selected workspace."
    )

    st.caption(
        "Chat history is displayed for convenience. "
        "Each question is processed independently."
    )

    if not st.session_state.chat_history:

        st.info(
            "Start by asking a question "
            "about your uploaded materials."
        )

        with st.expander("Example questions"):

            st.markdown(
                """
                - Explain the main concepts in my sources.
                - Explain PCA in simple language.
                - What is the difference between
                  overfitting and underfitting?
                - Explain gradient descent with an example.
                """
            )

    render_chat_history()

    question = st.chat_input(

        "Ask a question about your sources...",

        max_chars=2000,

        key=(
            f"chat_input_"
            f"{st.session_state.workspace_id}"
        )
    )

    if not question:

        return

    question = question.strip()

    if not question:

        return

    user_message = {
        "role": "user",
        "content": question
    }

    append_chat_message(
        user_message
    )

    with st.chat_message("user"):

        st.text(question)

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Retrieving relevant information "
                "and generating a grounded response..."
            ):

                result = request_agent(
                    question
                )

            append_chat_message({
                "role": "assistant",
                "result": result
            })

            render_agent_response(
                result
            )

        except APIClientError as error:

            error_message = str(error)

            append_chat_message({
                "role": "assistant",
                "content": error_message
            })

            st.error(error_message)


def build_notes_request(topic):

    return (
        "Generate structured study notes on "
        f"{topic}. "
        "Include an overview, important concepts, "
        "clear explanations, relevant examples "
        "where supported, and key revision points. "
        "Use only information from the uploaded "
        "learning materials."
    )


def render_notes_result():

    result = st.session_state.notes_result

    if result is None:

        return

    st.divider()

    st.subheader("Generated study notes")

    render_agent_response(
        result
    )

    if (
        result.get("status") != "success"
        or result.get("intent") != "notes"
    ):

        return

    notes_content = result["answer"]

    references = format_citations_markdown(
        result.get("sources", [])
    )

    download_content = (
        notes_content
        + "\n"
        + references
    )

    st.download_button(

        label="⬇️ Download study notes",

        data=download_content,

        file_name="learngraph_study_notes.md",

        mime="text/markdown",

        key="download_study_notes"
    )


def clear_notes():

    st.session_state.notes_result = None


def render_notes():

    st.subheader("Generate study notes")

    st.caption(
        "Create structured, source-grounded "
        "notes for learning and revision."
    )

    workspace_id = (
        st.session_state.workspace_id
    )

    with st.form(
        f"notes_form_{workspace_id}"
    ):

        topic = st.text_area(

            "Enter a topic",

            placeholder=(
                "e.g. Backpropagation, PCA, "
                "Activation functions"
            ),

            max_chars=500,

            height=100
        )

        submitted = st.form_submit_button(

            "Generate study notes",

            type="primary",

            use_container_width=True
        )

    if submitted:

        topic = topic.strip()

        if not topic:

            st.warning(
                "Please enter a topic."
            )

        else:

            st.session_state.notes_result = None

            question = build_notes_request(
                topic
            )

            try:

                with st.spinner(
                    "Retrieving source information "
                    "and generating study notes..."
                ):

                    result = request_agent(
                        question
                    )

                st.session_state.notes_result = (
                    result
                )

                if (
                    result.get("status") == "success"
                    and result.get("intent") != "notes"
                ):

                    st.warning(
                        "The agent did not classify "
                        "this request as study notes. "
                        "Try a more specific topic."
                    )

            except APIClientError as error:

                st.error(str(error))

    render_notes_result()

    if st.session_state.notes_result is not None:

        st.button(

            "Clear generated notes",

            key="clear_generated_notes",

            on_click=clear_notes
        )


def render_assistant(sources):

    st.header("AI Assistant")

    st.caption(
        f"Active workspace: "
        f"{st.session_state.workspace_name}"
    )

    if sources is None:

        st.error(
            "Unable to retrieve workspace sources."
        )

        if st.button(
            "Retry",
            key="assistant_retry"
        ):

            st.rerun()

        return

    if not sources:

        st.warning(
            "This workspace has no learning materials. "
            "Add at least one source before "
            "using the AI Assistant."
        )

        return

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Available sources",
        len(sources)
    )

    col2.metric(
        "Retrieval mode",
        st.session_state.retrieval_mode.capitalize()
    )

    col3.metric(
        "Top-k chunks",
        st.session_state.top_k
    )

    st.divider()

    mode = st.radio(

        "Learning mode",

        options=[
            "Ask questions",
            "Generate study notes"
        ],

        horizontal=True,

        key="assistant_learning_mode"
    )

    st.divider()

    if mode == "Ask questions":

        render_chat()

    else:

        render_notes()
