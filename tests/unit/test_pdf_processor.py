import pymupdf
import pytest

from documind_ai.documents.pdf_processor import (
    InvalidPDFError,
    NoExtractableTextError,
    extract_pages,
)


def create_pdf_bytes() -> bytes:
    document = pymupdf.open()

    first_page = document.new_page()
    first_page.insert_text(
        (72, 72),
        "DocuMind AI extracts document text.",
    )

    document.new_page()

    third_page = document.new_page()
    third_page.insert_text(
        (72, 72),
        "This is the third page.",
    )

    pdf_bytes = document.tobytes()
    document.close()

    return pdf_bytes


def test_extract_pages_preserves_original_page_numbers():
    pages = extract_pages(create_pdf_bytes())

    assert len(pages) == 3
    assert pages[0].page_number == 1
    assert pages[1].page_number == 2
    assert pages[2].page_number == 3

    assert "DocuMind AI" in pages[0].text
    assert pages[1].text.strip() == ""
    assert "third page" in pages[2].text


def test_extract_pages_rejects_invalid_pdf():
    with pytest.raises(InvalidPDFError):
        extract_pages(b"This is not a PDF file.")


def test_extract_pages_rejects_pdf_without_text():
    document = pymupdf.open()
    document.new_page()

    pdf_bytes = document.tobytes()
    document.close()

    with pytest.raises(NoExtractableTextError):
        extract_pages(pdf_bytes)
