
from pathlib import Path

import streamlit as st

from frontend.api_client import (
    api,
    APIClientError
)


MAX_SOURCES = 5

MB = 1024 * 1024


FILE_LIMITS = {
    ".pdf": 50 * MB,
    ".pptx": 50 * MB,

    ".mp3": 100 * MB,
    ".wav": 100 * MB,
    ".m4a": 100 * MB,
    ".flac": 100 * MB,
    ".ogg": 100 * MB,

    ".mp4": 250 * MB,
    ".mkv": 250 * MB,
    ".mov": 250 * MB,
    ".avi": 250 * MB,
    ".webm": 250 * MB
}


SOURCE_ICONS = {
    "pdf": "📄",
    "pptx": "📊",
    "audio": "🎧",
    "video": "🎬",
    "youtube": "▶️"
}


SOURCE_LABELS = {
    "pdf": "PDF Document",
    "pptx": "Presentation",
    "audio": "Audio",
    "video": "Video",
    "youtube": "YouTube"
}


def validate_uploaded_file(
    uploaded_file,
    sources
):

    if uploaded_file is None:

        return "Please select a file."

    filename = uploaded_file.name.strip()

    extension = Path(filename).suffix.lower()

    if extension not in FILE_LIMITS:

        return "Unsupported file format."

    if uploaded_file.size == 0:

        return "The selected file is empty."

    max_size = FILE_LIMITS[extension]

    if uploaded_file.size > max_size:

        return (
            f"File exceeds the maximum allowed "
            f"size of {max_size // MB} MB."
        )

    existing_names = {
        source["file_name"]
        for source in sources
    }

    if filename in existing_names:

        return (
            "A source with this filename "
            "already exists in this workspace."
        )

    if len(sources) >= MAX_SOURCES:

        return "Workspace source limit reached."

    return None


def save_ingestion_result(result):

    workspace_id = (
        st.session_state.workspace_id
    )

    st.session_state["last_ingestion"] = {
        "workspace_id": workspace_id,
        "result": result
    }

    # Change widget keys to clear old inputs.

    revision_key = (
        f"source_revision_{workspace_id}"
    )

    st.session_state[revision_key] = (
        st.session_state.get(
            revision_key,
            0
        ) + 1
    )

    st.rerun()


def render_ingestion_result():

    record = st.session_state.pop(
        "last_ingestion",
        None
    )

    if not record:

        return

    if (
        record["workspace_id"]
        != st.session_state.workspace_id
    ):

        return

    result = record["result"]

    st.success(
        "Source successfully processed and stored."
    )

    st.text(
        f"Source: {result['file_name']}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Source type",
        result["source_type"].upper()
    )

    col2.metric(
        "Chunks stored",
        result["chunk_count"]
    )

    col3.metric(
        "Processing time",
        f"{result['processing_time']:.2f}s"
    )

    with st.expander("Ingestion details"):

        st.json(result)


def render_capacity(sources):

    count = len(sources)

    remaining = max(
        MAX_SOURCES - count,
        0
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Registered sources",
        f"{count}/{MAX_SOURCES}"
    )

    col2.metric(
        "Available slots",
        remaining
    )

    st.progress(
        min(count / MAX_SOURCES, 1.0)
    )

    if remaining == 0:

        st.warning(
            "This workspace has reached its "
            "maximum capacity. Select or create "
            "another workspace to add more sources."
        )


def render_supported_formats():

    with st.expander(
        "Supported formats and limits"
    ):

        st.markdown(
            """
            | Source | Formats | Limit |
            |---|---|---|
            | PDF | PDF | 50 MB |
            | Presentation | PPTX | 50 MB |
            | Audio | MP3, WAV, M4A, FLAC, OGG | 100 MB |
            | Video | MP4, MKV, MOV, AVI, WEBM | 250 MB |
            | YouTube | Video URL | 30 minutes |
            """
        )

        st.caption(
            "PDFs and presentations are limited "
            "to 100 pages or slides."
        )

        st.caption(
            "Audio, video and YouTube transcripts "
            "are limited to 30 minutes."
        )

        st.caption(
            "Scanned PDFs without extractable "
            "text are not supported."
        )


def render_file_upload(sources):

    workspace_id = (
        st.session_state.workspace_id
    )

    revision = st.session_state.get(
        f"source_revision_{workspace_id}",
        0
    )

    st.subheader("Upload learning material")

    st.caption(
        "Upload one source at a time."
    )

    uploaded_file = st.file_uploader(

        "Choose a file",

        type=[
            extension.lstrip(".")
            for extension in FILE_LIMITS
        ],

        accept_multiple_files=False,

        key=(
            f"source_upload_"
            f"{workspace_id}_{revision}"
        )
    )

    if uploaded_file is not None:

        st.text(
            f"Selected file: {uploaded_file.name}"
        )

        st.caption(
            f"File size: "
            f"{uploaded_file.size / MB:.2f} MB"
        )

    validation_error = None

    if uploaded_file is not None:

        validation_error = (
            validate_uploaded_file(
                uploaded_file,
                sources
            )
        )

        if validation_error:

            st.warning(validation_error)

    disabled = (
        uploaded_file is None
        or validation_error is not None
        or len(sources) >= MAX_SOURCES
    )

    submitted = st.button(

        "Upload and process source",

        type="primary",

        use_container_width=True,

        disabled=disabled,

        key="process_uploaded_source"
    )

    if submitted:

        try:

            with st.spinner(
                "Extracting content, creating chunks, "
                "generating embeddings and storing "
                "the source. Please wait..."
            ):

                result = api.upload_source(

                    workspace_id=workspace_id,

                    filename=uploaded_file.name,

                    file_content=uploaded_file.getvalue(),

                    content_type=(
                        uploaded_file.type
                        or "application/octet-stream"
                    )
                )

            save_ingestion_result(result)

        except APIClientError as error:

            st.error(str(error))

            if error.status_code is None:

                st.info(
                    "Check the registered sources "
                    "before retrying. The backend "
                    "may still be processing the file."
                )


def render_youtube_upload(sources):

    workspace_id = (
        st.session_state.workspace_id
    )

    revision = st.session_state.get(
        f"source_revision_{workspace_id}",
        0
    )

    st.subheader("Add YouTube source")

    st.caption(
        "LearnGraph AI extracts available "
        "YouTube transcripts without "
        "downloading the video."
    )

    url = st.text_input(

        "YouTube video URL",

        placeholder=(
            "https://www.youtube.com/watch?v=..."
        ),

        max_chars=2048,

        key=(
            f"youtube_url_"
            f"{workspace_id}_{revision}"
        )
    )

    st.info(
        "The video must have an accessible "
        "transcript within the supported "
        "duration limit."
    )

    submitted = st.button(

        "Process YouTube source",

        type="primary",

        use_container_width=True,

        disabled=(
            not url.strip()
            or len(sources) >= MAX_SOURCES
        ),

        key="process_youtube_source"
    )

    if submitted:

        try:

            with st.spinner(
                "Retrieving transcript, creating "
                "chunks and generating embeddings..."
            ):

                result = api.ingest_youtube(

                    workspace_id=workspace_id,

                    url=url.strip()
                )

            save_ingestion_result(result)

        except APIClientError as error:

            st.error(str(error))

            if error.status_code is None:

                st.info(
                    "Refresh the source list before "
                    "retrying this request."
                )


def render_registered_sources(sources):

    st.subheader("Registered learning materials")

    if not sources:

        st.info(
            "No learning materials have been "
            "added to this workspace."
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


def render_sources(sources):

    st.header("Source management")

    st.caption(
        f"Active workspace: "
        f"{st.session_state.workspace_name}"
    )

    if sources is None:

        st.error(
            "Unable to retrieve registered sources."
        )

        if st.button("Retry"):

            st.rerun()

        return

    render_ingestion_result()

    render_capacity(sources)

    st.divider()

    if len(sources) < MAX_SOURCES:

        file_tab, youtube_tab = st.tabs(
            [
                "📁 Upload files",
                "▶️ YouTube"
            ]
        )

        with file_tab:

            render_file_upload(sources)

        with youtube_tab:

            render_youtube_upload(sources)

        render_supported_formats()

    st.divider()

    render_registered_sources(sources)

    if st.button(
        "Refresh source list",
        key="refresh_sources"
    ):

        st.rerun()
