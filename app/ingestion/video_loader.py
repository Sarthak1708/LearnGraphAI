from pathlib import Path

from app.transcription.transcription_engine import (
    transcribe_media
)


SUPPORTED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".mov",
    ".avi",
    ".webm"
}

MAX_VIDEO_FILE_SIZE = 250 * 1024 * 1024


def load_video(
    file_path: str,
    initial_prompt: str | None = None
) -> list[dict]:

    path = Path(file_path)

    # Validate file existence
    if not path.is_file():
        raise FileNotFoundError(
            f"Video file not found: {file_path}"
        )

    # Validate extension
    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(
            "Unsupported video file format."
        )

    # Validate file size
    if path.stat().st_size > MAX_VIDEO_FILE_SIZE:
        raise ValueError(
            "Video file exceeds the 250 MB limit."
        )

    # Use shared transcription engine
    documents = transcribe_media(
        file_path=str(path),
        source_type="video",
        initial_prompt=initial_prompt
    )

    return documents