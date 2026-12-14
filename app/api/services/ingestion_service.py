
import logging

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from typing import BinaryIO
from uuid import uuid4

from app.database.supabase_client import (
    get_supabase_client
)

from app.database.document_repository import (
    store_document_chunks,
    count_document_chunks,
    validate_chunk_metadata
)

from app.embeddings.embedding_generator import (
    generate_embeddings
)

from app.ingestion.ingestion_pipeline import (
    ingest_document
)

from app.utils.youtube_url import (
    extract_video_id,
    normalize_youtube_url
)

from app.api.services.workspace_service import (
    get_workspace,
    count_workspace_sources,
    MAX_SOURCES_PER_WORKSPACE
)


logger = logging.getLogger(__name__)


MB = 1024 * 1024

READ_BLOCK_SIZE = 1024 * 1024


FILE_TYPES = {
    ".pdf": ("pdf", 50 * MB),
    ".pptx": ("pptx", 50 * MB),

    ".mp3": ("audio", 100 * MB),
    ".wav": ("audio", 100 * MB),
    ".m4a": ("audio", 100 * MB),
    ".flac": ("audio", 100 * MB),
    ".ogg": ("audio", 100 * MB),

    ".mp4": ("video", 250 * MB),
    ".mkv": ("video", 250 * MB),
    ".mov": ("video", 250 * MB),
    ".avi": ("video", 250 * MB),
    ".webm": ("video", 250 * MB)
}


# Allow only one ingestion operation at a time

INGESTION_LOCK = Lock()


# Custom exceptions

class UnsupportedFileTypeError(Exception):
    pass


class FileTooLargeError(Exception):
    pass


class DuplicateSourceError(Exception):
    pass


class SourceLimitError(Exception):
    pass


class IngestionBusyError(Exception):
    pass


# Validate uploaded file name and extension

def validate_file_name(
    file_name: str
) -> tuple[str, str, int]:

    if not isinstance(file_name, str):

        raise ValueError(
            "Invalid file name."
        )

    file_name = file_name.strip()

    if (
        not file_name
        or len(file_name) > 200
        or file_name in {".", ".."}
    ):

        raise ValueError(
            "Invalid file name."
        )

    # Reject directory paths and unsafe characters

    invalid_characters = '<>:"/\\|?*'

    if (
        any(
            character in file_name
            for character in invalid_characters
        )
        or any(
            ord(character) < 32
            for character in file_name
        )
        or file_name.endswith(".")
    ):

        raise ValueError(
            "File name contains invalid characters."
        )

    # Reject reserved Windows device names

    reserved_names = {
        "CON", "PRN", "AUX", "NUL",
        *{f"COM{i}" for i in range(1, 10)},
        *{f"LPT{i}" for i in range(1, 10)}
    }

    if (
        file_name.split(".")[0].upper()
        in reserved_names
    ):

        raise ValueError(
            "Reserved file name is not allowed."
        )

    extension = Path(file_name).suffix.lower()

    if extension not in FILE_TYPES:

        raise UnsupportedFileTypeError(
            f"Unsupported file extension: {extension}"
        )

    source_type, max_size = FILE_TYPES[extension]

    return file_name, source_type, max_size


# Check whether the source already exists

def source_exists(
    workspace_id: str,
    file_name: str
) -> bool:

    client = get_supabase_client()

    response = (
        client.table("documents")
        .select("id")
        .eq("workspace_id", workspace_id)
        .eq("file_name", file_name)
        .limit(1)
        .execute()
    )

    return bool(response.data)


# Validate workspace before ingestion

def validate_source_registration(
    workspace_id: str,
    file_name: str
) -> None:

    get_workspace(workspace_id)

    if source_exists(
        workspace_id,
        file_name
    ):

        raise DuplicateSourceError(
            "This source already exists in the workspace."
        )

    source_count = count_workspace_sources(
        workspace_id
    )

    if source_count >= MAX_SOURCES_PER_WORKSPACE:

        raise SourceLimitError(
            "Maximum of 5 sources per workspace reached."
        )


# Save the uploaded file in bounded blocks

def save_uploaded_file(
    file: BinaryIO,
    destination: Path,
    max_size: int
) -> int:

    total_bytes = 0

    file.seek(0)

    try:

        with destination.open("wb") as output:

            while True:

                block = file.read(
                    READ_BLOCK_SIZE
                )

                if not block:
                    break

                total_bytes += len(block)

                if total_bytes > max_size:

                    raise FileTooLargeError(
                        f"File exceeds the "
                        f"{max_size // MB} MB limit."
                    )

                output.write(block)

        if total_bytes == 0:

            raise ValueError(
                "Uploaded file is empty."
            )

        return total_bytes

    except Exception:

        destination.unlink(
            missing_ok=True
        )

        raise


# Register a new document

def register_document(
    document_id: str,
    workspace_id: str,
    file_name: str,
    source_type: str
) -> None:

    client = get_supabase_client()

    try:

        response = (
            client.table("documents")
            .insert({
                "id": document_id,
                "workspace_id": workspace_id,
                "file_name": file_name,
                "source_type": source_type
            })
            .execute()
        )

    except Exception as error:

        if str(
            getattr(error, "code", "")
        ) == "23505":

            raise DuplicateSourceError(
                "This source already exists in the workspace."
            ) from error

        raise

    if not response.data:

        raise RuntimeError(
            "Document registration failed."
        )


# Delete a failed document registration

def cleanup_failed_document(
    document_id: str
) -> None:

    client = get_supabase_client()

    (
        client.table("documents")
        .delete()
        .eq("id", document_id)
        .execute()
    )


# Common ingestion and storage operation

def process_source(
    workspace_id: str,
    source_path: str,
    file_name: str,
    source_type: str
) -> dict:

    start_time = perf_counter()

    # Step 1: Extract and chunk source content

    chunks = ingest_document(
        file_path=source_path,
        chunk_size=1000,
        chunk_overlap=150
    )

    if not chunks:

        raise ValueError(
            "No readable chunks were generated."
        )

    # Step 2: Standardize and validate metadata

    for chunk in chunks:

        metadata = chunk["metadata"]

        metadata["source"] = file_name

        if metadata.get("source_type") != source_type:

            raise ValueError(
                "Unexpected source type."
            )

        validate_chunk_metadata(
            metadata
        )

        if not chunk["text"].strip():

            raise ValueError(
                "Empty chunk text detected."
            )

    # Step 3: Generate embeddings before database writes

    embeddings = generate_embeddings(
        chunks,
        batch_size=8
    )

    # Step 4: Generate a unique document ID

    document_id = str(uuid4())

    # Step 5: Register and store the source

    try:

        register_document(
            document_id=document_id,
            workspace_id=workspace_id,
            file_name=file_name,
            source_type=source_type
        )

        stored_count = store_document_chunks(
            document_id=document_id,
            chunks=chunks,
            embeddings=embeddings,
            batch_size=50
        )

        database_count = count_document_chunks(
            document_id
        )

        if (
            stored_count != len(chunks)
            or database_count != len(chunks)
        ):

            raise RuntimeError(
                "Stored chunk count does not match."
            )

    except Exception:

        # Delete only the newly generated document ID.
        # Existing documents are never targeted.

        try:

            cleanup_failed_document(
                document_id
            )

        except Exception:

            logger.exception(
                "Cleanup failed for document %s",
                document_id
            )

        raise

    elapsed = perf_counter() - start_time

    return {
        "status": "success",
        "document_id": document_id,
        "workspace_id": workspace_id,
        "file_name": file_name,
        "source_type": source_type,
        "chunk_count": database_count,
        "processing_time": round(elapsed, 4)
    }


# File ingestion

def ingest_uploaded_file(
    workspace_id: str,
    file_name: str,
    file: BinaryIO
) -> dict:

    file_name, source_type, max_size = (
        validate_file_name(file_name)
    )

    if not INGESTION_LOCK.acquire(
        blocking=False
    ):

        raise IngestionBusyError(
            "Another ingestion operation is running."
        )

    try:

        validate_source_registration(
            workspace_id,
            file_name
        )

        # Temporary directory is automatically removed

        with TemporaryDirectory(
            prefix="learngraph_"
        ) as temporary_directory:

            destination = (
                Path(temporary_directory)
                / file_name
            )

            save_uploaded_file(
                file=file,
                destination=destination,
                max_size=max_size
            )

            return process_source(
                workspace_id=workspace_id,
                source_path=str(destination),
                file_name=file_name,
                source_type=source_type
            )

    finally:

        INGESTION_LOCK.release()


# YouTube ingestion

def ingest_youtube_source(
    workspace_id: str,
    url: str
) -> dict:

    video_id = extract_video_id(url)

    normalized_url = normalize_youtube_url(url)

    file_name = f"YouTube: {video_id}"

    if not INGESTION_LOCK.acquire(
        blocking=False
    ):

        raise IngestionBusyError(
            "Another ingestion operation is running."
        )

    try:

        validate_source_registration(
            workspace_id,
            file_name
        )

        return process_source(
            workspace_id=workspace_id,
            source_path=normalized_url,
            file_name=file_name,
            source_type="youtube"
        )

    finally:

        INGESTION_LOCK.release()
