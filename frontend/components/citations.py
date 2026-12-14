
from urllib.parse import urlparse

import streamlit as st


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
    "audio": "Audio Recording",
    "video": "Video",
    "youtube": "YouTube"
}


def is_valid_source_url(url):

    if not isinstance(url, str):

        return False

    try:

        parsed = urlparse(url)

        return (
            parsed.scheme in {"http", "https"}
            and parsed.hostname in {
                "youtube.com",
                "www.youtube.com",
                "m.youtube.com",
                "youtu.be"
            }
            and parsed.username is None
            and parsed.password is None
        )

    except ValueError:

        return False


def render_citations(sources):

    if not sources:

        return

    with st.expander(
        f"📚 Referenced sources ({len(sources)})"
    ):

        for source in sources:

            source_id = source["source_id"]

            source_name = source["source"]

            source_type = source["source_type"]

            location = source["location"]

            source_url = source.get("source_url")

            icon = SOURCE_ICONS.get(
                source_type,
                "📁"
            )

            label = SOURCE_LABELS.get(
                source_type,
                source_type
            )

            with st.container(border=True):

                st.text(
                    f"{icon} [{source_id}] {source_name}"
                )

                st.caption(
                    f"{label} | {location}"
                )

                if is_valid_source_url(source_url):

                    st.markdown(
                        f"[Open referenced video]({source_url})"
                    )


def format_citations_markdown(sources):

    if not sources:

        return ""

    lines = [
        "",
        "## Referenced sources",
        ""
    ]

    for source in sources:

        source_id = source["source_id"]

        source_name = source["source"]

        location = source["location"]

        source_url = source.get("source_url")

        line = (
            f"- [{source_id}] "
            f"{source_name} — {location}"
        )

        if is_valid_source_url(source_url):

            line += f" — {source_url}"

        lines.append(line)

    return "\n".join(lines)
