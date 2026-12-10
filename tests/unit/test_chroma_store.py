# The test fixture creates a temporary ChromaDB directory
# It won't overwrite your actual document index

from types import SimpleNamespace

import pytest

from documind_ai.schemas.document import DocumentChunk
from documind_ai.vector_store.chroma_store import ChromaStore
from documind_ai.vector_store.exceptions import VectorDimensionMismatchError


@pytest.fixture
def chroma_store(tmp_path, monkeypatch):
    settings = SimpleNamespace(
        chroma_persist_directory=str(tmp_path / "chroma"),
        gemini_embedding_model="gemini-embedding-001",
        embedding_dimension=768,
    )

    monkeypatch.setattr(
        "documind_ai.vector_store.chroma_store.get_settings",
        lambda: settings,
    )

    return ChromaStore()


@pytest.fixture
def sample_chunks():
    return [
        DocumentChunk(
            chunk_id="chunk-001",
            chunk_index=0,
            page_number=1,
            text="Nexus provides financial integration infrastructure.",
            char_start=0,
            char_end=54,
        ),
        DocumentChunk(
            chunk_id="chunk-002",
            chunk_index=1,
            page_number=2,
            text="Financial reconciliation identifies transaction differences.",
            char_start=0,
            char_end=62,
        ),
    ]


@pytest.fixture
def sample_embeddings():
    first = [0.0] * 768
    first[0] = 1.0

    second = [0.0] * 768
    second[1] = 1.0

    return [first, second]


def test_store_document_chunks(
    chroma_store,
    sample_chunks,
    sample_embeddings,
):
    stored = chroma_store.add_document_chunks(
        "document-001",
        sample_chunks,
        sample_embeddings,
    )

    assert stored == 2
    assert chroma_store.count() == 2


def test_search_returns_document_metadata(
    chroma_store,
    sample_chunks,
    sample_embeddings,
):
    chroma_store.add_document_chunks(
        "document-001",
        sample_chunks,
        sample_embeddings,
    )

    results = chroma_store.search(
        query_embedding=sample_embeddings[0],
        n_results=1,
    )

    assert len(results) == 1
    assert results[0].document_id == "document-001"
    assert results[0].page_number == 1
    assert results[0].text == sample_chunks[0].text


def test_search_can_filter_by_document(
    chroma_store,
    sample_chunks,
    sample_embeddings,
):
    chroma_store.add_document_chunks(
        "document-001",
        sample_chunks,
        sample_embeddings,
    )

    results = chroma_store.search(
        query_embedding=sample_embeddings[0],
        n_results=5,
        document_id="document-001",
    )

    assert all(result.document_id == "document-001" for result in results)


def test_search_empty_collection_returns_empty_list(
    chroma_store,
):
    results = chroma_store.search(query_embedding=[1.0] + [0.0] * 767)

    assert results == []


def test_mismatched_embedding_count_is_rejected(
    chroma_store,
    sample_chunks,
    sample_embeddings,
):
    with pytest.raises(ValueError):
        chroma_store.add_document_chunks(
            "document-001",
            sample_chunks,
            sample_embeddings[:1],
        )


def test_wrong_vector_dimension_is_rejected(
    chroma_store,
):
    with pytest.raises(VectorDimensionMismatchError):
        chroma_store.search([1.0, 0.0])



def test_replace_document_chunks_removes_obsolete_vectors(
    chroma_store,
    sample_chunks,
    sample_embeddings,
):
    document_id = "document-001"

    # First index the original two chunks.
    chroma_store.add_document_chunks(
        document_id,
        sample_chunks,
        sample_embeddings,
    )

    assert chroma_store.count() == 2

    # Simulate reprocessing with a completely different chunk.
    updated_chunk = DocumentChunk(
        chunk_id="chunk-003",
        chunk_index=0,
        page_number=1,
        text="Updated financial reconciliation content.",
        char_start=0,
        char_end=42,
    )

    updated_embedding = [0.0] * 768
    updated_embedding[2] = 1.0

    # Replace the old vectors with the updated chunk.
    stored = chroma_store.replace_document_chunks(
        document_id,
        [updated_chunk],
        [updated_embedding],
    )

    assert stored == 1
    assert chroma_store.count() == 1

    # Verify that only the new chunk remains.
    results = chroma_store.collection.get(
        where={"document_id": document_id},
    )

    assert results["ids"] == [
        f"{document_id}:{updated_chunk.chunk_id}"
    ]
