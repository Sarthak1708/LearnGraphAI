from math import isfinite


def format_timestamp(seconds: float) -> str:

    if (
        not isinstance(seconds, (int, float))
        or not isfinite(seconds)
        or seconds < 0
    ):
        raise ValueError("Invalid timestamp.")

    total_seconds = int(seconds)

    hours, remainder = divmod(
        total_seconds, 3600
    )

    minutes, seconds = divmod(
        remainder, 60
    )

    if hours > 0:

        return (
            f"{hours:02d}:"
            f"{minutes:02d}:"
            f"{seconds:02d}"
        )

    return f"{minutes:02d}:{seconds:02d}"


def format_source_location(metadata: dict) -> str:

    source_type = metadata.get("source_type")

    if source_type == "pdf":

        return f"Page {metadata['page_number']}"

    elif source_type == "pptx":

        return f"Slide {metadata['slide_number']}"

    elif source_type in {
        "audio",
        "video",
        "youtube"
    }:

        start = format_timestamp(
            metadata["start_time"]
        )

        end = format_timestamp(
            metadata["end_time"]
        )

        return f"{start} - {end}"

    return "Location unavailable"


def build_source_link(metadata: dict) -> str | None:

    if metadata.get("source_type") != "youtube":

        return None

    source_url = metadata.get("source_url")

    start_time = metadata.get("start_time")

    if not source_url or start_time is None:

        return None

    return f"{source_url}&t={int(start_time)}s"

def format_citation(source: dict) -> str:

    source_id = source["source_id"]

    source_name = source["source"]

    source_type = source.get(
        "source_type", "pdf"
    )

    location = source.get("location")

    if not location:

        location = format_source_location(
            {
                **source,
                "source_type": source_type
            }
        )

    citation = (
        f"[{source_id}] "
        f"{source_name} | "
        f"{location}"
    )

    source_url = source.get("source_url")

    if source_type == "youtube" and source_url:

        citation += f"\n    URL: {source_url}"

    return citation