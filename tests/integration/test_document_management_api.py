import json

import pytest
from fastapi.testclient import TestClient

from backend.dependencies.services import get_indexing_service
from backend.main import app
from documind_ai.documents import document_manager
from documind_ai.documents.exceptions import DocumentNotFoundError


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


def create_document(
    directory,
    document_id="test-document-001",
    filename="sample.pdf",
):
    document = {
        "document_id": document_id,
        "filename": filename,
        "created_at": "2026-12-12T10:00:00+00:00",
        "page_count": 2,
        "chunk_count": 5,
        "chunk_size": 1000,
        "overlap": 150,
        "chunks": [{"text": "Internal document content"}],
    }

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{document_id}.json"
    path.write_text(json.dumps(document), encoding="utf-8")

    return document


def test_list_documents(client, tmp_path, monkeypatch):
    monkeypatch.setattr(document_manager, "PROCESSED_DIR", tmp_path)

    create_document(tmp_path)

    response = client.get("/api/v1/documents")

    assert response.status_code == 200
    assert response.json()["count"] == 1
    assert response.json()["documents"][0]["document_id"] == ("test-document-001")
    assert "chunks" not in response.json()["documents"][0]


def test_get_document(client, tmp_path, monkeypatch):
    monkeypatch.setattr(document_manager, "PROCESSED_DIR", tmp_path)

    create_document(tmp_path)

    response = client.get("/api/v1/documents/test-document-001")

    assert response.status_code == 200
    assert response.json()["filename"] == "sample.pdf"
    assert response.json()["page_count"] == 2
    assert "chunks" not in response.json()


def test_get_missing_document_returns_404(client, tmp_path, monkeypatch):
    monkeypatch.setattr(document_manager, "PROCESSED_DIR", tmp_path)

    response = client.get("/api/v1/documents/does-not-exist")

    assert response.status_code == 404


def test_index_document(client):
    class FakeIndexingService:
        def index_document(self, document_id):
            return {
                "document_id": document_id,
                "chunk_count": 5,
                "stored_count": 5,
                "total_vectors": 71,
            }

    app.dependency_overrides[get_indexing_service] = lambda: FakeIndexingService()

    response = client.post("/api/v1/documents/test-document-001/index")

    assert response.status_code == 200
    assert response.json() == {
        "document_id": "test-document-001",
        "chunk_count": 5,
        "stored_count": 5,
        "total_vectors": 71,
    }


def test_index_missing_document_returns_404(client):
    class FakeIndexingService:
        def index_document(self, document_id):
            raise DocumentNotFoundError(f"Document '{document_id}' was not found.")

    app.dependency_overrides[get_indexing_service] = lambda: FakeIndexingService()

    response = client.post("/api/v1/documents/does-not-exist/index")

    assert response.status_code == 404
