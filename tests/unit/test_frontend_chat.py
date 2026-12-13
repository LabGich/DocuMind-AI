"""Tests for the frontend chat interface helpers."""

from unittest.mock import MagicMock

from frontend.components.chat import _get_document_names


def test_get_document_names_returns_document_id_mapping():
    api_client = MagicMock()

    api_client.list_documents.return_value = {
        "count": 2,
        "documents": [
            {
                "document_id": "doc-001",
                "filename": "report.pdf",
            },
            {
                "document_id": "doc-002",
                "filename": "proposal.pdf",
            },
        ],
    }

    result = _get_document_names(api_client)

    assert result == {
        "doc-001": "report.pdf",
        "doc-002": "proposal.pdf",
    }

    api_client.list_documents.assert_called_once()


def test_get_document_names_returns_empty_mapping_for_empty_library():
    api_client = MagicMock()

    api_client.list_documents.return_value = {
        "count": 0,
        "documents": [],
    }

    result = _get_document_names(api_client)

    assert result == {}


def test_get_document_names_handles_api_error(monkeypatch):
    from frontend.components import chat

    api_client = MagicMock()

    api_client.list_documents.side_effect = chat.APIClientError("Backend unavailable")

    error_mock = MagicMock()
    monkeypatch.setattr(chat.st, "error", error_mock)

    result = _get_document_names(api_client)

    assert result == {}
    error_mock.assert_called_once_with(
        "Could not retrieve the document library: Backend unavailable"
    )
