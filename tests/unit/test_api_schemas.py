import pytest
from pydantic import ValidationError

from documind_ai.schemas.api import (
    AskRequest,
    DocumentMetadataResponse,
    IndexDocumentResponse,
)


def test_ask_request_uses_default_result_count():
    request = AskRequest(question="What is Nexus?")

    assert request.question == "What is Nexus?"
    assert request.n_results == 5
    assert request.document_id is None


def test_ask_request_accepts_document_filter():
    request = AskRequest(
        question="What is Nexus?",
        n_results=10,
        document_id="document-001",
    )

    assert request.n_results == 10
    assert request.document_id == "document-001"


@pytest.mark.parametrize("n_results", [0, -1, 21])
def test_ask_request_rejects_invalid_result_count(n_results):
    with pytest.raises(ValidationError):
        AskRequest(
            question="What is Nexus?",
            n_results=n_results,
        )


def test_ask_request_rejects_empty_question():
    with pytest.raises(ValidationError):
        AskRequest(question="")


def test_document_metadata_response():
    document = DocumentMetadataResponse(
        document_id="document-001",
        filename="sample.pdf",
        created_at="2026-12-11T12:00:00+00:00",
        page_count=2,
        chunk_count=5,
        chunk_size=1000,
        overlap=150,
    )

    assert document.document_id == "document-001"
    assert document.page_count == 2
    assert document.created_at.year == 2026


def test_document_metadata_rejects_invalid_page_count():
    with pytest.raises(ValidationError):
        DocumentMetadataResponse(
            document_id="document-001",
            filename="sample.pdf",
            created_at="2026-12-11T12:00:00+00:00",
            page_count=0,
            chunk_count=5,
            chunk_size=1000,
            overlap=150,
        )


def test_index_response():
    response = IndexDocumentResponse(
        document_id="document-001",
        chunk_count=5,
        stored_count=5,
        total_vectors=20,
    )

    assert response.stored_count == 5
    assert response.total_vectors == 20


def test_ask_request_rejects_whitespace_question():
    with pytest.raises(ValidationError):
        AskRequest(question="   ")
