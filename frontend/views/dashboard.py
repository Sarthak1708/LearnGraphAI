import streamlit as st

from frontend.session import navigate_to


SOURCE_LABELS = {
    "pdf": "PDF Document",
    "pptx": "Presentation",
    "audio": "Audio",
    "video": "Video",
    "youtube": "YouTube"
}


SOURCE_ICONS = {
    "pdf": "📄",
    "pptx": "📊",
    "audio": "🎧",
    "video": "🎬",
    "youtube": "▶️"
}


MAX_SOURCES = 5


def render_dashboard_metrics(sources):

    source_count = len(sources)

    available_slots = max(
        MAX_SOURCES - source_count,
        0
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Learning sources",
        source_count
    )

    col2.metric(
        "Available slots",
        available_slots
    )

    col3.metric(
        "Supported formats",
        5
    )

    col4.metric(
        "Retrieval modes",
        3
    )


def render_quick_actions():

    st.subheader("Start learning")

    actions = [
        {
            "title": "📂 Learning sources",
            "description": (
                "Upload documents, presentations "
                "and multimedia learning materials."
            ),
            "button": "Manage sources",
            "page": "Sources",
            "key": "dashboard_sources"
        },
        {
            "title": "💬 AI Assistant",
            "description": (
                "Ask questions and generate "
                "source-grounded study notes."
            ),
            "button": "Open assistant",
            "page": "AI Assistant",
            "key": "dashboard_assistant"
        },
        {
            "title": "📝 Quiz Studio",
            "description": (
                "Generate interactive MCQs "
                "and evaluate your understanding."
            ),
            "button": "Generate quiz",
            "page": "Quiz Studio",
            "key": "dashboard_quiz"
        }
    ]

    columns = st.columns(3)

    for column, action in zip(columns, actions):

        with column:

            with st.container(border=True):

                st.markdown(
                    f"#### {action['title']}"
                )

                st.caption(
                    action["description"]
                )

                st.button(
                    action["button"],
                    key=action["key"],
                    on_click=navigate_to,
                    args=(action["page"],),
                    use_container_width=True
                )


def render_source_distribution(sources):

    st.subheader("Source distribution")

    counts = {
        source_type: 0
        for source_type in SOURCE_LABELS
    }

    for source in sources:

        source_type = source["source_type"]

        if source_type in counts:

            counts[source_type] += 1

    columns = st.columns(5)

    for column, source_type in zip(
        columns,
        counts
    ):

        with column:

            st.metric(
                label=(
                    f"{SOURCE_ICONS[source_type]} "
                    f"{SOURCE_LABELS[source_type]}"
                ),
                value=counts[source_type]
            )


def render_source_list(sources):

    st.subheader("Your learning materials")

    if not sources:

        st.info(
            "This workspace does not contain "
            "any learning materials yet."
        )

        st.button(
            "Add your first source",
            key="dashboard_add_first_source",
            on_click=navigate_to,
            args=("Sources",)
        )

        return

    for index, source in enumerate(
        sources,
        start=1
    ):

        source_type = source["source_type"]

        icon = SOURCE_ICONS.get(
            source_type,
            "📁"
        )

        label = SOURCE_LABELS.get(
            source_type,
            source_type
        )

        with st.container(border=True):

            col1, col2 = st.columns([4, 1])

            with col1:

                st.text(
                    f"{index}. {icon} "
                    f"{source['file_name']}"
                )

            with col2:

                st.caption(label)


def render_architecture_overview():

    with st.expander("How LearnGraph AI works"):

        st.markdown(
            """
            **1. Multi-source ingestion**

            Extract learning content from PDFs,
            presentations, audio, video and YouTube.

            **2. Embeddings and storage**

            Convert text chunks into vector embeddings
            and store them in Supabase.

            **3. Advanced retrieval**

            Combine semantic search, keyword search,
            Reciprocal Rank Fusion and reranking.

            **4. Agentic reasoning**

            LangGraph identifies intent, retrieves
            relevant context and performs corrective
            retrieval when necessary.

            **5. Learning features**

            Generate source-grounded answers,
            structured notes and interactive quizzes.
            """
        )


def render_dashboard(sources):

    st.header("Learning overview")

    st.caption(
        f"Active workspace: "
        f"{st.session_state.workspace_name}"
    )

    if sources is None:

        st.warning(
            "Unable to retrieve workspace information."
        )

        return

    render_dashboard_metrics(sources)

    st.divider()

    render_quick_actions()

    st.divider()

    render_source_distribution(sources)

    st.divider()

    render_source_list(sources)

    st.divider()

    render_architecture_overview()