import json

import pytest

from documind_ai.documents import document_manager
from documind_ai.documents.exceptions import (
    DocumentNotFoundError,
    ProcessedDocumentError,
)


def make_document(document_id: str, filename: str) -> dict:
    return {
        "document_id": document_id,
        "filename": filename,
        "created_at": "2026-12-11T12:00:00+00:00",
        "page_count": 2,
        "chunk_count": 3,
        "chunk_size": 1000,
        "overlap": 150,
        "chunks": [{"chunk_id": "chunk-1", "text": "Example content"}],
    }


def test_get_document_returns_metadata_without_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(document_manager, "PROCESSED_DIR", tmp_path)

    document_id = "document-001"
    payload = make_document(document_id, "sample.pdf")

    (tmp_path / f"{document_id}.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    result = document_manager.get_document(document_id)

    assert result["document_id"] == document_id
    assert result["filename"] == "sample.pdf"
    assert result["chunk_count"] == 3
    assert "chunks" not in result


def test_get_document_raises_when_document_does_not_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(document_manager, "PROCESSED_DIR", tmp_path)

    with pytest.raises(DocumentNotFoundError):
        document_manager.get_document("missing-document")


def test_get_document_rejects_corrupted_json(tmp_path, monkeypatch):
    monkeypatch.setattr(document_manager, "PROCESSED_DIR", tmp_path)

    document_id = "document-002"

    (tmp_path / f"{document_id}.json").write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ProcessedDocumentError):
        document_manager.get_document(document_id)


def test_list_documents_returns_newest_first(tmp_path, monkeypatch):
    monkeypatch.setattr(document_manager, "PROCESSED_DIR", tmp_path)

    older = make_document("document-older", "older.pdf")
    older["created_at"] = "2026-12-10T12:00:00+00:00"

    newer = make_document("document-newer", "newer.pdf")
    newer["created_at"] = "2026-12-11T12:00:00+00:00"

    for payload in (older, newer):
        path = tmp_path / f"{payload['document_id']}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

    result = document_manager.list_documents()

    assert len(result) == 2
    assert result[0]["document_id"] == "document-newer"
    assert result[1]["document_id"] == "document-older"
    assert all("chunks" not in item for item in result)
