"""Tests for the frontend document library."""

from frontend.components.document_library import (
    MAX_UPLOAD_SIZE_BYTES,
    validate_pdf_upload,
)


def test_validate_pdf_upload_accepts_valid_pdf():
    content = b"%PDF-1.7\nSample PDF content"

    result = validate_pdf_upload(
        filename="report.pdf",
        content=content,
    )

    assert result is None


def test_validate_pdf_upload_rejects_non_pdf_extension():
    result = validate_pdf_upload(
        filename="report.docx",
        content=b"%PDF-1.7\nSample content",
    )

    assert result == "Only PDF files are supported."


def test_validate_pdf_upload_rejects_empty_file():
    result = validate_pdf_upload(
        filename="report.pdf",
        content=b"",
    )

    assert result == "The uploaded file is empty."


def test_validate_pdf_upload_rejects_oversized_file():
    content = b"%PDF-1.7\n" + b"a" * MAX_UPLOAD_SIZE_BYTES

    result = validate_pdf_upload(
        filename="large.pdf",
        content=content,
    )

    assert result == "The PDF exceeds the maximum upload size of 20 MB."


def test_validate_pdf_upload_rejects_invalid_pdf_signature():
    result = validate_pdf_upload(
        filename="invalid.pdf",
        content=b"This is not a PDF file.",
    )

    assert result == ("The uploaded file does not appear to be a valid PDF.")


def test_validate_pdf_upload_accepts_header_within_first_1024_bytes():
    content = b" " * 500 + b"%PDF-1.7\nSample PDF content"

    result = validate_pdf_upload(
        filename="report.pdf",
        content=content,
    )

    assert result is None
