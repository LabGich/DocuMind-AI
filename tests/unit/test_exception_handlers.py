
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.exception_handlers import register_exception_handlers
from documind_ai.ai.exceptions import EmbeddingGenerationError
from documind_ai.core.exceptions import DocuMindError
from documind_ai.documents.exceptions import (
    DocumentNotFoundError,
    InvalidPDFError,
    NoExtractableTextError,
    ProcessedDocumentError,
)


def create_test_app() -> FastAPI:
    app = FastAPI()

    register_exception_handlers(app)

    @app.get("/missing")
    async def missing_document():
        raise DocumentNotFoundError("Document not found.")

    @app.get("/invalid-pdf")
    async def invalid_pdf():
        raise InvalidPDFError("Invalid PDF.")

    @app.get("/no-text")
    async def no_text():
        raise NoExtractableTextError("No extractable text.")

    @app.get("/corrupted")
    async def corrupted_document():
        raise ProcessedDocumentError("Internal storage details.")

    @app.get("/embedding-error")
    async def embedding_error():
        raise EmbeddingGenerationError("Internal Gemini details.")

    @app.get("/application-error")
    async def application_error():
        raise DocuMindError("Internal application details.")

    return app


def test_document_not_found_returns_404():
    client = TestClient(create_test_app())

    response = client.get("/missing")

    assert response.status_code == 404
    assert response.json()["detail"] == "Document not found."


def test_invalid_pdf_returns_400():
    client = TestClient(create_test_app())

    response = client.get("/invalid-pdf")

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid PDF."


def test_no_extractable_text_returns_422():
    client = TestClient(create_test_app())

    response = client.get("/no-text")

    assert response.status_code == 422


def test_corrupted_document_returns_safe_500():
    client = TestClient(
        create_test_app(),
        raise_server_exceptions=False,
    )

    response = client.get("/corrupted")

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "The stored document could not be processed."
    )
    assert "Internal storage details" not in response.text


def test_embedding_failure_returns_safe_503():
    client = TestClient(
        create_test_app(),
        raise_server_exceptions=False,
    )

    response = client.get("/embedding-error")

    assert response.status_code == 503
    assert "Internal Gemini details" not in response.text


def test_unexpected_application_error_returns_safe_500():
    client = TestClient(
        create_test_app(),
        raise_server_exceptions=False,
    )

    response = client.get("/application-error")

    assert response.status_code == 500
    assert "Internal application details" not in response.text
