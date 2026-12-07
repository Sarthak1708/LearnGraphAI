from pathlib import Path

from app.transcription.transcription_engine import (
    transcribe_media
)


SUPPORTED_AUDIO_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".m4a",
    ".flac",
    ".ogg"
}

MAX_FILE_SIZE = 100 * 1024 * 1024


def load_audio(
    file_path: str,
    initial_prompt: str | None = None
) -> list[dict]:

    path = Path(file_path)

    # Validate file existence
    if not path.is_file():
        raise FileNotFoundError(
            f"Audio file not found: {file_path}"
        )

    # Validate file extension
    if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
        raise ValueError(
            "Unsupported audio file format."
        )

    # Validate file size
    if path.stat().st_size > MAX_FILE_SIZE:
        raise ValueError(
            "Audio file exceeds the 100 MB limit."
        )

    # Delegate transcription to shared engine
    return transcribe_media(
        file_path=str(path),
        source_type="audio",
        initial_prompt=initial_prompt
    )