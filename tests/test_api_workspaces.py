from unittest.mock import patch

import pytest

from fastapi.testclient import TestClient

from app.api.main import create_app

from app.api.services.workspace_service import (
    WorkspaceNotFoundError,
    DuplicateWorkspaceError
)


WORKSPACE_ID = "11111111-1111-4111-8111-111111111111"

DOCUMENT_ID = "22222222-2222-4222-8222-222222222222"

ROUTE_MODULE = "app.api.routes.workspaces"


@pytest.fixture
def client():

    with TestClient(create_app()) as test_client:

        yield test_client


@pytest.fixture
def sample_workspace():

    return {
        "id": WORKSPACE_ID,
        "name": "Machine Learning"
    }


@pytest.fixture
def sample_source():

    return {
        "id": DOCUMENT_ID,
        "workspace_id": WORKSPACE_ID,
        "file_name": "sample.pdf",
        "source_type": "pdf"
    }


def test_list_workspaces(
    client,
    sample_workspace
):

    with patch(
        f"{ROUTE_MODULE}.list_workspaces",
        return_value=[sample_workspace]
    ):

        response = client.get(
            "/api/v1/workspaces"
        )

    assert response.status_code == 200

    assert response.json() == [
        sample_workspace
    ]


def test_empty_workspace_list(client):

    with patch(
        f"{ROUTE_MODULE}.list_workspaces",
        return_value=[]
    ):

        response = client.get(
            "/api/v1/workspaces"
        )

    assert response.status_code == 200

    assert response.json() == []


def test_create_workspace(
    client,
    sample_workspace
):

    with patch(
        f"{ROUTE_MODULE}.create_workspace",
        return_value=sample_workspace
    ) as mocked_service:

        response = client.post(
            "/api/v1/workspaces",
            json={
                "name": "Machine Learning"
            }
        )

    assert response.status_code == 201

    assert response.json() == sample_workspace

    mocked_service.assert_called_once_with(
        name="Machine Learning"
    )


def test_duplicate_workspace(client):

    with patch(
        f"{ROUTE_MODULE}.create_workspace",
        side_effect=DuplicateWorkspaceError(
            "A workspace with this name already exists."
        )
    ):

        response = client.post(
            "/api/v1/workspaces",
            json={
                "name": "Machine Learning"
            }
        )

    assert response.status_code == 409


@pytest.mark.parametrize(
    "name",
    ["", "   ", "a" * 101]
)
def test_invalid_workspace_name(
    client,
    name
):

    with patch(
        f"{ROUTE_MODULE}.create_workspace"
    ) as mocked_service:

        response = client.post(
            "/api/v1/workspaces",
            json={"name": name}
        )

    assert response.status_code == 422

    mocked_service.assert_not_called()


def test_workspace_name_stripped(
    client,
    sample_workspace
):

    with patch(
        f"{ROUTE_MODULE}.create_workspace",
        return_value=sample_workspace
    ) as mocked_service:

        response = client.post(
            "/api/v1/workspaces",
            json={
                "name": "  Machine Learning  "
            }
        )

    assert response.status_code == 201

    mocked_service.assert_called_once_with(
        name="Machine Learning"
    )


def test_list_workspace_sources(
    client,
    sample_source
):

    with patch(
        f"{ROUTE_MODULE}.list_workspace_sources",
        return_value=[sample_source]
    ) as mocked_service:

        response = client.get(
            f"/api/v1/workspaces/{WORKSPACE_ID}/sources"
        )

    assert response.status_code == 200

    assert response.json() == [
        sample_source
    ]

    mocked_service.assert_called_once_with(
        workspace_id=WORKSPACE_ID
    )


def test_empty_workspace_sources(client):

    with patch(
        f"{ROUTE_MODULE}.list_workspace_sources",
        return_value=[]
    ):

        response = client.get(
            f"/api/v1/workspaces/{WORKSPACE_ID}/sources"
        )

    assert response.status_code == 200

    assert response.json() == []


def test_workspace_not_found(client):

    with patch(
        f"{ROUTE_MODULE}.list_workspace_sources",
        side_effect=WorkspaceNotFoundError(
            "Workspace not found."
        )
    ):

        response = client.get(
            f"/api/v1/workspaces/{WORKSPACE_ID}/sources"
        )

    assert response.status_code == 404


def test_invalid_workspace_uuid(client):

    with patch(
        f"{ROUTE_MODULE}.list_workspace_sources"
    ) as mocked_service:

        response = client.get(
            "/api/v1/workspaces/invalid-id/sources"
        )

    assert response.status_code == 422

    mocked_service.assert_not_called()


def test_list_workspaces_database_error(client):

    with patch(
        f"{ROUTE_MODULE}.list_workspaces",
        side_effect=RuntimeError(
            "Database unavailable"
        )
    ):

        response = client.get(
            "/api/v1/workspaces"
        )

    assert response.status_code == 500

    assert response.json()["detail"] == (
        "Unable to retrieve workspaces."
    )


def test_create_workspace_database_error(client):

    with patch(
        f"{ROUTE_MODULE}.create_workspace",
        side_effect=RuntimeError(
            "Database unavailable"
        )
    ):

        response = client.post(
            "/api/v1/workspaces",
            json={
                "name": "Machine Learning"
            }
        )

    assert response.status_code == 500


def test_list_sources_database_error(client):

    with patch(
        f"{ROUTE_MODULE}.list_workspace_sources",
        side_effect=RuntimeError(
            "Database unavailable"
        )
    ):

        response = client.get(
            f"/api/v1/workspaces/{WORKSPACE_ID}/sources"
        )

    assert response.status_code == 500