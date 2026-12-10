import json

import pymupdf

from documind_ai.documents import document_manager


def create_pdf_bytes() -> bytes:
    document = pymupdf.open()

    page = document.new_page()
    page.insert_text(
        (72, 72), "DocuMind AI processes documents and creates searchable chunks."
    )

    pdf_bytes = document.tobytes()
    document.close()

    return pdf_bytes


def test_ingest_pdf_saves_original_and_processed_document(
    tmp_path,
    monkeypatch,
):
    upload_dir = tmp_path / "uploads"
    processed_dir = tmp_path / "processed"

    monkeypatch.setattr(document_manager, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(document_manager, "PROCESSED_DIR", processed_dir)

    result = document_manager.ingest_pdf(
        pdf_bytes=create_pdf_bytes(),
        filename="sample.pdf",
        chunk_size=100,
        overlap=20,
    )

    document_id = result["document_id"]

    pdf_path = upload_dir / f"{document_id}.pdf"
    json_path = processed_dir / f"{document_id}.json"

    assert pdf_path.exists()
    assert json_path.exists()

    saved_document = json.loads(json_path.read_text(encoding="utf-8"))

    assert saved_document["document_id"] == document_id
    assert saved_document["filename"] == "sample.pdf"
    assert saved_document["page_count"] == 1
    assert saved_document["chunk_count"] >= 1
    assert saved_document["chunks"][0]["page_number"] == 1
