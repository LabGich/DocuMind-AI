# The fake embedding has 768 dimensions, but only the first two values are non-zero
# The test checks that our normalization produces a unit-length vector

from types import SimpleNamespace

import pytest

from documind_ai.ai.embedding_service import EmbeddingService
from documind_ai.ai.exceptions import EmbeddingGenerationError


class FakeModels:
    def __init__(self):
        self.calls = []

    def embed_content(self, **kwargs):
        self.calls.append(kwargs)

        texts = kwargs["contents"]

        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(
                    values=[3.0, 4.0, 0.0] + [0.0] * 765
                )
                for _ in texts
            ]
        )


class FakeClient:
    def __init__(self):
        self.models = FakeModels()


@pytest.fixture
def embedding_service(monkeypatch):
    settings = SimpleNamespace(
        gemini_api_key="test-key",
        gemini_embedding_model="gemini-embedding-001",
        embedding_dimension=768,
    )

    monkeypatch.setattr(
        "documind_ai.ai.embedding_service.get_settings",
        lambda: settings,
    )

    return EmbeddingService(client=FakeClient())


def test_embed_documents_returns_normalized_vectors(
    embedding_service,
):
    vectors = embedding_service.embed_documents(
        ["First document", "Second document"]
    )

    assert len(vectors) == 2
    assert len(vectors[0]) == 768

    magnitude = sum(value ** 2 for value in vectors[0]) ** 0.5

    assert magnitude == pytest.approx(1.0)


def test_embed_query_uses_retrieval_query_task(
    embedding_service,
):
    embedding_service.embed_query("What is Nexus?")

    call = embedding_service.client.models.calls[0]

    assert call["config"].task_type == "RETRIEVAL_QUERY"


def test_embed_documents_uses_retrieval_document_task(
    embedding_service,
):
    embedding_service.embed_documents(["Document content"])

    call = embedding_service.client.models.calls[0]

    assert call["config"].task_type == "RETRIEVAL_DOCUMENT"


def test_empty_query_is_rejected(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.embed_query("   ")


def test_empty_document_is_rejected(embedding_service):
    with pytest.raises(ValueError):
        embedding_service.embed_documents([""])


def test_missing_embeddings_are_rejected(monkeypatch):
    settings = SimpleNamespace(
        gemini_api_key="test-key",
        gemini_embedding_model="gemini-embedding-001",
        embedding_dimension=768,
    )

    monkeypatch.setattr(
        "documind_ai.ai.embedding_service.get_settings",
        lambda: settings,
    )

    class EmptyModels:
        def embed_content(self, **kwargs):
            return SimpleNamespace(embeddings=[])

    client = SimpleNamespace(models=EmptyModels())
    service = EmbeddingService(client=client)

    with pytest.raises(EmbeddingGenerationError):
        service.embed_documents(["Some content"])