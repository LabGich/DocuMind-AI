import pytest
from pydantic import ValidationError

from documind_ai.schemas.document import DocumentChunk


def test_document_chunk_accepts_valid_data():
    chunk = DocumentChunk(
        chunk_id="document123_0",
        chunk_index=0,
        page_number=1,
        text="DocuMind AI processes documents.",
        char_start=0,
        char_end=33,
    )

    assert chunk.chunk_id == "document123_0"
    assert chunk.page_number == 1
    assert chunk.text == "DocuMind AI processes documents."


def test_document_chunk_rejects_invalid_page_number():
    with pytest.raises(ValidationError):
        DocumentChunk(
            chunk_id="document123_0",
            chunk_index=0,
            page_number=0,
            text="Some document text.",
            char_start=0,
            char_end=19,
        )


def test_document_chunk_rejects_invalid_character_offsets():
    with pytest.raises(ValidationError):
        DocumentChunk(
            chunk_id="document123_0",
            chunk_index=0,
            page_number=1,
            text="Some document text.",
            char_start=20,
            char_end=10,
        )


def test_document_chunk_is_immutable():
    chunk = DocumentChunk(
        chunk_id="document123_0",
        chunk_index=0,
        page_number=1,
        text="Some document text.",
        char_start=0,
        char_end=19,
    )

    with pytest.raises(ValidationError):
        chunk.page_number = 2
