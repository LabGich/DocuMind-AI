import pytest

from documind_ai.rag.exceptions import RetrieverError
from documind_ai.rag.retriever import Retriever
from documind_ai.schemas.document import RetrievedChunk


@pytest.fixture
def sample_chunk():
    return RetrievedChunk(
        chunk_id="chunk-001",
        document_id="document-001",
        chunk_index=0,
        page_number=2,
        text="Nexus connects financial systems.",
        distance=0.2,
    )


def test_retriever_embeds_question_and_searches(sample_chunk):
    class FakeEmbeddingService:
        def embed_query(self, question):
            assert question == "What does Nexus do?"
            return [0.1, 0.2]

    class FakeVectorStore:
        def search(self, query_embedding, n_results, document_id):
            assert query_embedding == [0.1, 0.2]
            assert n_results == 3
            assert document_id == "document-001"
            return [sample_chunk]

    retriever = Retriever(
        embedding_service=FakeEmbeddingService(),
        vector_store=FakeVectorStore(),
    )

    results = retriever.retrieve(
        question="What does Nexus do?",
        n_results=3,
        document_id="document-001",
    )

    assert results == [sample_chunk]


def test_retriever_rejects_empty_question():
    retriever = Retriever(
        embedding_service=object(),
        vector_store=object(),
    )

    with pytest.raises(ValueError, match="Question cannot be empty"):
        retriever.retrieve("   ")


def test_retriever_wraps_service_failures():
    class FailingEmbeddingService:
        def embed_query(self, question):
            raise RuntimeError("Embedding service unavailable")

    retriever = Retriever(
        embedding_service=FailingEmbeddingService(),
        vector_store=object(),
    )

    with pytest.raises(RetrieverError):
        retriever.retrieve("What does Nexus do?")
