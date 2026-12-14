
from unittest.mock import patch

import pytest

from fastapi.testclient import TestClient

from app.api.main import create_app

from app.api.services.workspace_service import (
    WorkspaceNotFoundError
)

from app.api.services.ingestion_service import (
    UnsupportedFileTypeError,
    FileTooLargeError,
    DuplicateSourceError,
    SourceLimitError,
    IngestionBusyError
)

from app.ingestion.youtube_loader import (
    YouTubeIngestionError
)


WORKSPACE_ID = "11111111-1111-4111-8111-111111111111"

DOCUMENT_ID = "22222222-2222-4222-8222-222222222222"

ROUTE_MODULE = "app.api.routes.sources"

YOUTUBE_URL = "https://youtu.be/wtDDjBOfTZo"


@pytest.fixture
def client():

    with TestClient(create_app()) as test_client:

        yield test_client


@pytest.fixture
def sample_result():

    return {
        "status": "success",
        "document_id": DOCUMENT_ID,
        "workspace_id": WORKSPACE_ID,
        "file_name": "sample.pdf",
        "source_type": "pdf",
        "chunk_count": 10,
        "processing_time": 2.5
    }


def upload_request(client):

    return client.post(
        "/api/v1/sources/upload",
        data={
            "workspace_id": WORKSPACE_ID
        },
        files={
            "file": (
                "sample.pdf",
                b"sample content",
                "application/pdf"
            )
        }
    )


def test_upload_success(
    client,
    sample_result
):

    with patch(
        f"{ROUTE_MODULE}.ingest_uploaded_file",
        return_value=sample_result
    ) as mocked_service:

        response = upload_request(client)

    assert response.status_code == 201

    assert response.json() == sample_result

    arguments = mocked_service.call_args.kwargs

    assert arguments["workspace_id"] == WORKSPACE_ID

    assert arguments["file_name"] == "sample.pdf"


def test_upload_missing_file(client):

    with patch(
        f"{ROUTE_MODULE}.ingest_uploaded_file"
    ) as mocked_service:

        response = client.post(
            "/api/v1/sources/upload",
            data={
                "workspace_id": WORKSPACE_ID
            }
        )

    assert response.status_code == 422

    mocked_service.assert_not_called()


def test_upload_missing_workspace(client):

    response = client.post(
        "/api/v1/sources/upload",
        files={
            "file": (
                "sample.pdf",
                b"sample content"
            )
        }
    )

    assert response.status_code == 422


def test_upload_invalid_workspace(client):

    response = client.post(
        "/api/v1/sources/upload",
        data={
            "workspace_id": "invalid"
        },
        files={
            "file": (
                "sample.pdf",
                b"sample content"
            )
        }
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "error,expected_status",
    [
        (WorkspaceNotFoundError("Missing"), 404),
        (UnsupportedFileTypeError("Unsupported"), 415),
        (FileTooLargeError("Too large"), 413),
        (DuplicateSourceError("Duplicate"), 409),
        (SourceLimitError("Limit reached"), 409),
        (IngestionBusyError("Busy"), 503),
        (ValueError("Invalid content"), 400),
        (RuntimeError("Database failure"), 500)
    ]
)
def test_upload_error_handling(
    client,
    error,
    expected_status
):

    with patch(
        f"{ROUTE_MODULE}.ingest_uploaded_file",
        side_effect=error
    ):

        response = upload_request(client)

    assert response.status_code == expected_status


def test_youtube_success(
    client,
    sample_result
):

    sample_result["source_type"] = "youtube"

    sample_result["file_name"] = (
        "YouTube: wtDDjBOfTZo"
    )

    with patch(
        f"{ROUTE_MODULE}.ingest_youtube_source",
        return_value=sample_result
    ) as mocked_service:

        response = client.post(
            "/api/v1/sources/youtube",
            json={
                "workspace_id": WORKSPACE_ID,
                "url": YOUTUBE_URL
            }
        )

    assert response.status_code == 201

    assert response.json() == sample_result

    mocked_service.assert_called_once_with(
        workspace_id=WORKSPACE_ID,
        url=YOUTUBE_URL
    )


def test_youtube_empty_url(client):

    response = client.post(
        "/api/v1/sources/youtube",
        json={
            "workspace_id": WORKSPACE_ID,
            "url": ""
        }
    )

    assert response.status_code == 422


def test_youtube_invalid_workspace(client):

    response = client.post(
        "/api/v1/sources/youtube",
        json={
            "workspace_id": "invalid",
            "url": YOUTUBE_URL
        }
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "error,expected_status",
    [
        (ValueError("Invalid URL"), 400),
        (YouTubeIngestionError("No captions"), 502),
        (WorkspaceNotFoundError("Missing"), 404),
        (DuplicateSourceError("Duplicate"), 409),
        (SourceLimitError("Limit reached"), 409),
        (IngestionBusyError("Busy"), 503),
        (RuntimeError("Database failure"), 500)
    ]
)
def test_youtube_error_handling(
    client,
    error,
    expected_status
):

    with patch(
        f"{ROUTE_MODULE}.ingest_youtube_source",
        side_effect=error
    ):

        response = client.post(
            "/api/v1/sources/youtube",
            json={
                "workspace_id": WORKSPACE_ID,
                "url": YOUTUBE_URL
            }
        )

    assert response.status_code == expected_status


def test_internal_error_details_hidden(client):

    with patch(
        f"{ROUTE_MODULE}.ingest_uploaded_file",
        side_effect=RuntimeError(
            "Private database error details"
        )
    ):

        response = upload_request(client)

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Unable to ingest the source."
    )

    assert "Private database" not in response.text
