"""Tests for the FastAPI endpoints."""

import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

from src.api.server import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data
    assert "documents_indexed" in data


def test_query_endpoint_requires_body(client):
    response = client.post("/query", json={})
    assert response.status_code == 422


def test_query_validates_min_length(client):
    response = client.post("/query", json={"query": ""})
    assert response.status_code == 422


def test_query_validates_top_k_bounds(client):
    response = client.post("/query", json={"query": "test", "top_k": 0})
    assert response.status_code == 422

    response = client.post("/query", json={"query": "test", "top_k": 100})
    assert response.status_code == 422


def test_ingest_requires_file(client):
    response = client.post("/ingest")
    assert response.status_code == 422


def test_openapi_docs_available(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "RAG Pipeline API"
