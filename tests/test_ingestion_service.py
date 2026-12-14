
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import numpy as np
import pytest

from app.api.services import ingestion_service as service

from app.api.services.workspace_service import (
    WorkspaceNotFoundError
)


WORKSPACE_ID = "11111111-1111-4111-8111-111111111111"

DOCUMENT_ID = "22222222-2222-4222-8222-222222222222"

MODULE = "app.api.services.ingestion_service"


@pytest.fixture
def sample_chunks():

    return [
        {
            "text": "PCA reduces dimensionality.",
            "metadata": {
                "chunk_id": (
                    "33333333-3333-4333-8333-333333333333"
                ),
                "chunk_index": 1,
                "source": "sample.pdf",
                "source_type": "pdf",
                "page_number": 1
            }
        }
    ]


@pytest.fixture
def mocked_processing(sample_chunks):

    embeddings = np.zeros(
        (1, 384),
        dtype=np.float32
    )

    embeddings[0, 0] = 1.0

    with (
        patch(
            f"{MODULE}.ingest_document",
            return_value=sample_chunks
        ) as ingestion,

        patch(
            f"{MODULE}.generate_embeddings",
            return_value=embeddings
        ) as embedding,

        patch(
            f"{MODULE}.register_document"
        ) as registration,

        patch(
            f"{MODULE}.store_document_chunks",
            return_value=1
        ) as storage,

        patch(
            f"{MODULE}.count_document_chunks",
            return_value=1
        ) as count,

        patch(
            f"{MODULE}.cleanup_failed_document"
        ) as cleanup,

        patch(
            f"{MODULE}.uuid4",
            return_value=UUID(DOCUMENT_ID)
        )
    ):

        yield {
            "ingestion": ingestion,
            "embedding": embedding,
            "registration": registration,
            "storage": storage,
            "count": count,
            "cleanup": cleanup
        }


# File name validation

@pytest.mark.parametrize(
    "file_name,expected_type",
    [
        ("sample.pdf", "pdf"),
        ("sample.pptx", "pptx"),
        ("sample.mp3", "audio"),
        ("sample.wav", "audio"),
        ("sample.mp4", "video"),
        ("sample.mkv", "video"),
        ("sample.PDF", "pdf")
    ]
)
def test_supported_file_types(
    file_name,
    expected_type
):

    name, source_type, max_size = (
        service.validate_file_name(file_name)
    )

    assert name == file_name

    assert source_type == expected_type

    assert max_size > 0


@pytest.mark.parametrize(
    "file_name",
    ["sample.exe", "sample.txt", "sample.zip"]
)
def test_unsupported_file_types(file_name):

    with pytest.raises(
        service.UnsupportedFileTypeError
    ):

        service.validate_file_name(
            file_name
        )


@pytest.mark.parametrize(
    "file_name",
    [
        "",
        " ",
        "../sample.pdf",
        "folder/sample.pdf",
        "folder\\sample.pdf",
        "CON.pdf",
        "sample?.pdf"
    ]
)
def test_invalid_file_names(file_name):

    with pytest.raises(ValueError):

        service.validate_file_name(
            file_name
        )


# Temporary file handling

def test_save_uploaded_file(tmp_path):

    destination = tmp_path / "sample.pdf"

    size = service.save_uploaded_file(
        file=BytesIO(b"sample content"),
        destination=destination,
        max_size=100
    )

    assert size == 14

    assert destination.read_bytes() == (
        b"sample content"
    )


def test_empty_file_rejected(tmp_path):

    destination = tmp_path / "sample.pdf"

    with pytest.raises(ValueError):

        service.save_uploaded_file(
            file=BytesIO(b""),
            destination=destination,
            max_size=100
        )

    assert not destination.exists()


def test_oversized_file_rejected(tmp_path):

    destination = tmp_path / "sample.pdf"

    with pytest.raises(
        service.FileTooLargeError
    ):

        service.save_uploaded_file(
            file=BytesIO(b"123456"),
            destination=destination,
            max_size=5
        )

    assert not destination.exists()


# Workspace and source validation

def test_valid_source_registration():

    with (
        patch(f"{MODULE}.get_workspace"),

        patch(
            f"{MODULE}.source_exists",
            return_value=False
        ),

        patch(
            f"{MODULE}.count_workspace_sources",
            return_value=4
        )
    ):

        service.validate_source_registration(
            WORKSPACE_ID,
            "sample.pdf"
        )


def test_duplicate_source_rejected():

    with (
        patch(f"{MODULE}.get_workspace"),

        patch(
            f"{MODULE}.source_exists",
            return_value=True
        ),

        patch(
            f"{MODULE}.count_workspace_sources"
        ) as count
    ):

        with pytest.raises(
            service.DuplicateSourceError
        ):

            service.validate_source_registration(
                WORKSPACE_ID,
                "sample.pdf"
            )

    count.assert_not_called()


def test_source_limit_rejected():

    with (
        patch(f"{MODULE}.get_workspace"),

        patch(
            f"{MODULE}.source_exists",
            return_value=False
        ),

        patch(
            f"{MODULE}.count_workspace_sources",
            return_value=5
        )
    ):

        with pytest.raises(
            service.SourceLimitError
        ):

            service.validate_source_registration(
                WORKSPACE_ID,
                "sample.pdf"
            )


def test_missing_workspace_rejected():

    with patch(
        f"{MODULE}.get_workspace",
        side_effect=WorkspaceNotFoundError(
            "Workspace not found."
        )
    ):

        with pytest.raises(
            WorkspaceNotFoundError
        ):

            service.validate_source_registration(
                WORKSPACE_ID,
                "sample.pdf"
            )


# Common processing tests

def test_process_source_success(
    mocked_processing
):

    result = service.process_source(
        workspace_id=WORKSPACE_ID,
        source_path="sample.pdf",
        file_name="sample.pdf",
        source_type="pdf"
    )

    assert result["status"] == "success"

    assert result["document_id"] == DOCUMENT_ID

    assert result["chunk_count"] == 1

    assert result["processing_time"] >= 0

    mocked_processing[
        "registration"
    ].assert_called_once()

    mocked_processing[
        "storage"
    ].assert_called_once()

    mocked_processing[
        "cleanup"
    ].assert_not_called()


def test_empty_chunks_rejected(
    mocked_processing
):

    mocked_processing[
        "ingestion"
    ].return_value = []

    with pytest.raises(ValueError):

        service.process_source(
            WORKSPACE_ID,
            "sample.pdf",
            "sample.pdf",
            "pdf"
        )

    mocked_processing[
        "embedding"
    ].assert_not_called()

    mocked_processing[
        "registration"
    ].assert_not_called()


def test_embedding_failure_no_database_write(
    mocked_processing
):

    mocked_processing[
        "embedding"
    ].side_effect = RuntimeError(
        "Embedding failure"
    )

    with pytest.raises(RuntimeError):

        service.process_source(
            WORKSPACE_ID,
            "sample.pdf",
            "sample.pdf",
            "pdf"
        )

    mocked_processing[
        "registration"
    ].assert_not_called()


def test_storage_failure_cleanup(
    mocked_processing
):

    mocked_processing[
        "storage"
    ].side_effect = RuntimeError(
        "Storage failure"
    )

    with pytest.raises(RuntimeError):

        service.process_source(
            WORKSPACE_ID,
            "sample.pdf",
            "sample.pdf",
            "pdf"
        )

    mocked_processing[
        "cleanup"
    ].assert_called_once_with(
        DOCUMENT_ID
    )


def test_count_mismatch_cleanup(
    mocked_processing
):

    mocked_processing[
        "count"
    ].return_value = 0

    with pytest.raises(RuntimeError):

        service.process_source(
            WORKSPACE_ID,
            "sample.pdf",
            "sample.pdf",
            "pdf"
        )

    mocked_processing[
        "cleanup"
    ].assert_called_once_with(
        DOCUMENT_ID
    )


def test_registration_failure_cleanup(
    mocked_processing
):

    mocked_processing[
        "registration"
    ].side_effect = RuntimeError(
        "Registration failure"
    )

    with pytest.raises(RuntimeError):

        service.process_source(
            WORKSPACE_ID,
            "sample.pdf",
            "sample.pdf",
            "pdf"
        )

    mocked_processing[
        "storage"
    ].assert_not_called()

    mocked_processing[
        "cleanup"
    ].assert_called_once_with(
        DOCUMENT_ID
    )


# Uploaded file orchestration

def test_upload_temporary_file_cleanup():

    captured_paths = []

    def fake_process(**kwargs):

        path = Path(
            kwargs["source_path"]
        )

        captured_paths.append(path)

        assert path.exists()

        assert path.read_bytes() == b"sample"

        return {
            "status": "success"
        }

    with (
        patch(
            f"{MODULE}.validate_source_registration"
        ),

        patch(
            f"{MODULE}.process_source",
            side_effect=fake_process
        )
    ):

        result = service.ingest_uploaded_file(
            workspace_id=WORKSPACE_ID,
            file_name="sample.pdf",
            file=BytesIO(b"sample")
        )

    assert result["status"] == "success"

    assert not captured_paths[0].exists()

    assert not service.INGESTION_LOCK.locked()


def test_upload_failure_releases_lock():

    with (
        patch(
            f"{MODULE}.validate_source_registration"
        ),

        patch(
            f"{MODULE}.process_source",
            side_effect=RuntimeError(
                "Processing failure"
            )
        )
    ):

        with pytest.raises(RuntimeError):

            service.ingest_uploaded_file(
                WORKSPACE_ID,
                "sample.pdf",
                BytesIO(b"sample")
            )

    assert not service.INGESTION_LOCK.locked()


def test_concurrent_ingestion_rejected():

    service.INGESTION_LOCK.acquire()

    try:

        with pytest.raises(
            service.IngestionBusyError
        ):

            service.ingest_uploaded_file(
                WORKSPACE_ID,
                "sample.pdf",
                BytesIO(b"sample")
            )

    finally:

        service.INGESTION_LOCK.release()


# YouTube orchestration

def test_youtube_ingestion_success():

    with (
        patch(
            f"{MODULE}.validate_source_registration"
        ) as validation,

        patch(
            f"{MODULE}.process_source",
            return_value={
                "status": "success"
            }
        ) as processing
    ):

        result = service.ingest_youtube_source(
            WORKSPACE_ID,
            "https://youtu.be/wtDDjBOfTZo"
        )

    assert result["status"] == "success"

    validation.assert_called_once_with(
        WORKSPACE_ID,
        "YouTube: wtDDjBOfTZo"
    )

    processing.assert_called_once_with(
        workspace_id=WORKSPACE_ID,
        source_path=(
            "https://www.youtube.com/watch?v=wtDDjBOfTZo"
        ),
        file_name="YouTube: wtDDjBOfTZo",
        source_type="youtube"
    )

    assert not service.INGESTION_LOCK.locked()


def test_invalid_youtube_url():

    with patch(
        f"{MODULE}.process_source"
    ) as processing:

        with pytest.raises(ValueError):

            service.ingest_youtube_source(
                WORKSPACE_ID,
                "https://example.com/video"
            )

    processing.assert_not_called()


def test_youtube_failure_releases_lock():

    with (
        patch(
            f"{MODULE}.validate_source_registration"
        ),

        patch(
            f"{MODULE}.process_source",
            side_effect=RuntimeError(
                "Processing failure"
            )
        )
    ):

        with pytest.raises(RuntimeError):

            service.ingest_youtube_source(
                WORKSPACE_ID,
                "https://youtu.be/wtDDjBOfTZo"
            )

    assert not service.INGESTION_LOCK.locked()
