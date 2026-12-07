import re

from urllib.parse import urlparse, parse_qs


SUPPORTED_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "youtu.be"
}

VIDEO_ID_PATTERN = re.compile(
    r"[A-Za-z0-9_-]{11}"
)


def extract_video_id(url: str) -> str:

    # Step 1: Validate input
    if not isinstance(url, str) or not url.strip():

        raise ValueError(
            "YouTube URL cannot be empty."
        )

    url = url.strip()

    # Step 2: Handle URLs without a scheme
    if "://" not in url:

        url = "https://" + url

    # Step 3: Parse URL
    parsed_url = urlparse(url)

    if parsed_url.scheme not in {"http", "https"}:

        raise ValueError(
            "Invalid YouTube URL scheme."
        )

    hostname = parsed_url.hostname

    # Step 4: Validate domain
    if hostname not in SUPPORTED_HOSTS:

        raise ValueError(
            "Invalid YouTube domain."
        )

    if parsed_url.username or parsed_url.password:

        raise ValueError(
            "YouTube URL cannot contain credentials."
        )

    video_id = None

    path_parts = [
        part
        for part in parsed_url.path.split("/")
        if part
    ]

    # Step 5: Handle shortened URLs
    if hostname == "youtu.be":

        if len(path_parts) == 1:

            video_id = path_parts[0]

    # Step 6: Handle standard watch URLs
    elif parsed_url.path == "/watch":

        query_params = parse_qs(
            parsed_url.query
        )

        video_ids = query_params.get("v", [])

        if len(video_ids) == 1:

            video_id = video_ids[0]

    # Step 7: Handle shorts, embed and live URLs
    elif (
        len(path_parts) == 2
        and path_parts[0] in {
            "shorts",
            "embed",
            "live"
        }
    ):

        video_id = path_parts[1]

    # Step 8: Validate video ID
    if (
        not video_id
        or not VIDEO_ID_PATTERN.fullmatch(video_id)
    ):

        raise ValueError(
            "Invalid or missing YouTube video ID."
        )

    return video_id


def normalize_youtube_url(url: str) -> str:

    video_id = extract_video_id(url)

    return (
        f"https://www.youtube.com/watch?v={video_id}"
    )

def is_youtube_url(url: str) -> bool:

    try:

        extract_video_id(url)

        return True

    except ValueError:

        return False