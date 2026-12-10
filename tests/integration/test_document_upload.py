import pymupdf
from fastapi.testclient import TestClient

from backend.main import app
from documind_ai.documents import document_manager

client = TestClient(app)


def create_pdf_bytes() -> bytes:
    document = pymupdf.open()

    page = document.new_page()
    page.insert_text((72, 72), "This document tests the DocuMind AI upload endpoint.")

    pdf_bytes = document.tobytes()
    document.close()

    return pdf_bytes


def test_upload_pdf_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(
        document_manager,
        "UPLOAD_DIR",
        tmp_path / "uploads",
    )

    monkeypatch.setattr(
        document_manager,
        "PROCESSED_DIR",
        tmp_path / "processed",
    )

    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "sample.pdf",
                create_pdf_bytes(),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 201

    body = response.json()

    assert body["message"] == ("Document uploaded and processed successfully.")

    assert body["document"]["filename"] == "sample.pdf"
    assert body["document"]["chunk_count"] >= 1


def test_upload_rejects_non_pdf_file():
    response = client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "sample.txt",
                b"This is a text file.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only PDF files are supported."
