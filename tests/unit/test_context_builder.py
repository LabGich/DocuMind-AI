from documind_ai.rag.context_builder import ContextBuilder
from documind_ai.schemas.document import RetrievedChunk


def make_chunk(chunk_id, text):
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id="document-001",
        chunk_index=0,
        page_number=3,
        text=text,
        distance=0.2,
    )


def test_context_builder_includes_chunk_metadata_and_text():
    builder = ContextBuilder()

    chunks = [
        make_chunk("chunk-001", "Nexus connects APIs."),
        make_chunk("chunk-002", "Nexus standardises financial data."),
    ]

    context = builder.build(chunks)

    assert "Document ID: document-001" in context.text
    assert "Chunk ID: chunk-001" in context.text
    assert "Page: 3" in context.text
    assert "Nexus connects APIs." in context.text
    assert "Nexus standardises financial data." in context.text
    assert len(context.chunks) == 2


def test_context_builder_removes_duplicate_chunks():
    builder = ContextBuilder()

    chunk = make_chunk("chunk-001", "Nexus connects APIs.")

    context = builder.build([chunk, chunk])

    assert len(context.chunks) == 1
    assert context.text.count("Nexus connects APIs.") == 1


def test_context_builder_handles_empty_results():
    context = ContextBuilder().build([])

    assert context.text == ""
    assert context.chunks == ()
