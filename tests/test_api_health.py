import pytest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.main import app, create_app


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_application_instance():
    assert isinstance(app, FastAPI)


def test_root_status_code(client):
    response = client.get("/")
    assert response.status_code == 200


def test_root_response(client):
    response = client.get("/")
    data = response.json()

    assert data["name"] == "LearnGraph AI"
    assert data["version"] == "0.1.0"
    assert data["documentation"] == "/docs"
    assert "description" in data


def test_health_status_code(client):
    response = client.get("/health")
    assert response.status_code == 200


def test_health_response(client):
    response = client.get("/health")

    assert response.json() == {
        "status": "healthy",
        "service": "LearnGraph AI",
        "version": "0.1.0"
    }


def test_swagger_documentation(client):
    response = client.get("/docs")

    assert response.status_code == 200
    assert "swagger" in response.text.lower()


def test_redoc_documentation(client):
    response = client.get("/redoc")
    assert response.status_code == 200


def test_openapi_schema(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    data = response.json()

    assert data["info"]["title"] == "LearnGraph AI"
    assert "/" in data["paths"]
    assert "/health" in data["paths"]


def test_unknown_endpoint(client):
    response = client.get("/unknown-endpoint")
    assert response.status_code == 404


def test_application_factory():
    first_app = create_app()
    second_app = create_app()

    assert isinstance(first_app, FastAPI)
    assert isinstance(second_app, FastAPI)
    assert first_app is not second_app