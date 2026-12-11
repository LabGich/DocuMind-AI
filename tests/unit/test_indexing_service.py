from documind_ai.documents.exceptions import ProcessedDocumentError
from documind_ai.indexing.indexing_service import IndexingService


class FakeEmbeddingService:
    def embed_documents(self, texts):
        return [[0.1, 0.2] for _ in texts]


class FakeVectorStore:
    def replace_document_chunks(self, document_id, chunks, embeddings):
        assert document_id == "document-001"
        assert len(chunks) == 2
        assert len(embeddings) == 2

        return len(chunks)

    def count(self):
        return 2


def test_index_document(monkeypatch):
    from documind_ai.indexing import indexing_service

    payload = {
        "document_id": "document-001",
        "chunks": [
            {
                "chunk_id": "chunk-1",
                "chunk_index": 0,
                "page_number": 1,
                "text": "First document chunk.",
                "char_start": 0,
                "char_end": 21,
            },
            {
                "chunk_id": "chunk-2",
                "chunk_index": 1,
                "page_number": 1,
                "text": "Second document chunk.",
                "char_start": 22,
                "char_end": 45,
            },
        ],
    }

    monkeypatch.setattr(
        indexing_service,
        "load_processed_document",
        lambda document_id: payload,
    )

    service = IndexingService(
        embedding_service=FakeEmbeddingService(),
        vector_store=FakeVectorStore(),
    )

    result = service.index_document("document-001")

    assert result["chunk_count"] == 2
    assert result["stored_count"] == 2
    assert result["total_vectors"] == 2


def test_index_document_rejects_empty_chunks(monkeypatch):
    from documind_ai.indexing import indexing_service

    monkeypatch.setattr(
        indexing_service,
        "load_processed_document",
        lambda document_id: {
            "document_id": document_id,
            "chunks": [],
        },
    )

    service = IndexingService(
        embedding_service=FakeEmbeddingService(),
        vector_store=FakeVectorStore(),
    )

    try:
        service.index_document("document-001")
        raise AssertionError("Expected ProcessedDocumentError")

    except ProcessedDocumentError:
        pass
