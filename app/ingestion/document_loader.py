from pathlib import Path

from app.ingestion.pdf_loader import load_pdf

from app.ingestion.pptx_loader import load_pptx

from app.ingestion.audio_loader import (
    load_audio,
    SUPPORTED_AUDIO_EXTENSIONS
)

from app.ingestion.video_loader import (
    load_video,
    SUPPORTED_VIDEO_EXTENSIONS
)

from app.ingestion.youtube_loader import load_youtube

from app.utils.youtube_url import is_youtube_url


SUPPORTED_LOADERS = {
    ".pdf": load_pdf,
    ".pptx": load_pptx
}


for extension in SUPPORTED_AUDIO_EXTENSIONS:

    SUPPORTED_LOADERS[extension] = load_audio


for extension in SUPPORTED_VIDEO_EXTENSIONS:

    SUPPORTED_LOADERS[extension] = load_video


def load_document(
    file_path: str,
    initial_prompt: str | None = None
) -> list[dict]:

    # Step 1: Handle YouTube URLs
    if is_youtube_url(file_path):

        documents = load_youtube(file_path)

        if not documents:

            raise ValueError(
                "No readable content found in the YouTube video."
            )

        return documents

    # Reject unsupported or malformed web URLs
    if file_path.strip().lower().startswith(
        ("http://", "https://")
    ):

        raise ValueError(
            "Unsupported or invalid source URL."
        )

    # Step 2: Handle local files
    path = Path(file_path)

    if not path.is_file():

        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    extension = path.suffix.lower()

    # Step 3: Validate file format
    if extension not in SUPPORTED_LOADERS:

        raise ValueError(
            f"Unsupported file format: {extension}. "
            f"Supported formats: "
            f"{', '.join(sorted(SUPPORTED_LOADERS))}"
        )

    loader = SUPPORTED_LOADERS[extension]

    # Step 4: Forward transcription prompt
    if (
        extension in SUPPORTED_AUDIO_EXTENSIONS
        or extension in SUPPORTED_VIDEO_EXTENSIONS
    ):

        documents = loader(
            str(path),
            initial_prompt=initial_prompt
        )

    else:

        documents = loader(str(path))

    # Step 5: Validate output
    if not documents:

        raise ValueError(
            "No readable content found in the file."
        )

    return documents