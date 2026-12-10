import pytest

from documind_ai.documents.text_chunker import chunk_text, clean_text


def test_clean_text_normalizes_whitespace():
    text = "Hello    world.\r\n\r\n\r\nThis   is a test."

    result = clean_text(text)

    assert result == "Hello world.\nThis is a test."


def test_chunk_text_creates_overlapping_chunks():
    text = "word " * 500

    chunks = chunk_text(
        text,
        chunk_size=100,
        overlap=20,
    )

    assert len(chunks) > 1

    assert all(len(chunk.text) <= 100 for chunk in chunks)

    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1

    assert chunks[1].char_start < chunks[0].char_end


def test_chunks_do_not_start_or_end_inside_words():
    text = (
        "The first paragraph contains several important words. "
        "The second paragraph contains additional useful information. "
        "The third paragraph explains the remaining details."
    )

    chunks = chunk_text(text, chunk_size=70, overlap=15)

    for chunk in chunks:
        if chunk.char_start > 0:
            assert text[chunk.char_start - 1].isspace()

        if chunk.char_end < len(text):
            assert text[chunk.char_end].isspace()


def test_chunker_prefers_sentence_boundaries():
    text = (
        "The first sentence explains the integration infrastructure. "
        "The second sentence explains financial reconciliation. "
        "The third sentence explains transaction investigation."
    )

    chunks = chunk_text(text, chunk_size=100, overlap=20)

    assert len(chunks) > 1

    for chunk in chunks[:-1]:
        assert chunk.text.endswith((".", "!", "?"))


def test_chunker_preserves_character_offsets():
    text = "First sentence is here. Second sentence is here. Third sentence is here."

    chunks = chunk_text(text, chunk_size=40, overlap=10)

    for chunk in chunks:
        assert text[chunk.char_start : chunk.char_end] == chunk.text


def test_chunk_text_handles_empty_input():
    assert chunk_text("") == []


def test_chunk_text_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_text("Hello world", chunk_size=100, overlap=100)

    with pytest.raises(ValueError):
        chunk_text("Hello world", chunk_size=0, overlap=0)
