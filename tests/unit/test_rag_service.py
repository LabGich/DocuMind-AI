import json

import pytest

from documind_ai.rag.exceptions import AnswerGenerationError
from documind_ai.rag.rag_service import (
    ABSTENTION_ANSWER,
    RAGService,
)
from documind_ai.schemas.document import RetrievedChunk


@pytest.fixture
def sample_chunk():
    return RetrievedChunk(
        chunk_id="chunk-001",
        document_id="document-001",
        chunk_index=0,
        page_number=7,
        text="Nexus standardises financial data from different providers.",
        distance=0.2,
    )


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, question, n_results, document_id):
        return self.chunks


def test_rag_service_returns_grounded_answer_and_source(sample_chunk):
    def fake_response_generator(prompt, instructions):
        assert "Nexus standardises financial data" in prompt

        return json.dumps(
            {
                "answer": "Nexus standardises financial data from different providers.",
                "cited_chunk_ids": ["chunk-001"],
                "insufficient_information": False,
            }
        )

    service = RAGService(
        retriever=FakeRetriever([sample_chunk]),
        response_generator=fake_response_generator,
    )

    result = service.answer_question("How does Nexus handle financial data?")

    assert result.answer.startswith("Nexus standardises")
    assert result.insufficient_information is False
    assert len(result.sources) == 1
    assert result.sources[0].document_id == "document-001"
    assert result.sources[0].chunk_id == "chunk-001"
    assert result.sources[0].page_number == 7
    assert result.sources[0].excerpt == sample_chunk.text


def test_rag_service_abstains_when_no_chunks_are_retrieved():
    def response_generator_should_not_run(**kwargs):
        pytest.fail("Gemini should not be called without retrieved evidence.")

    service = RAGService(
        retriever=FakeRetriever([]),
        response_generator=response_generator_should_not_run,
    )

    result = service.answer_question("What is the answer?")

    assert result.answer == ABSTENTION_ANSWER
    assert result.sources == []
    assert result.insufficient_information is True


def test_rag_service_abstains_when_model_reports_insufficient_evidence(
    sample_chunk,
):
    def fake_response_generator(**kwargs):
        return json.dumps(
            {
                "answer": "I don't have enough evidence.",
                "cited_chunk_ids": [],
                "insufficient_information": True,
            }
        )

    service = RAGService(
        retriever=FakeRetriever([sample_chunk]),
        response_generator=fake_response_generator,
    )

    result = service.answer_question("What is the answer?")

    assert result.answer == ABSTENTION_ANSWER
    assert result.sources == []
    assert result.insufficient_information is True


def test_rag_service_rejects_unknown_citation(sample_chunk):
    def fake_response_generator(**kwargs):
        return json.dumps(
            {
                "answer": "Some answer.",
                "cited_chunk_ids": ["invented-chunk"],
                "insufficient_information": False,
            }
        )

    service = RAGService(
        retriever=FakeRetriever([sample_chunk]),
        response_generator=fake_response_generator,
    )

    with pytest.raises(AnswerGenerationError, match="not retrieved"):
        service.answer_question("What is the answer?")


def test_rag_service_rejects_answer_without_citations(sample_chunk):
    def fake_response_generator(**kwargs):
        return json.dumps(
            {
                "answer": "An unsupported answer.",
                "cited_chunk_ids": [],
                "insufficient_information": False,
            }
        )

    service = RAGService(
        retriever=FakeRetriever([sample_chunk]),
        response_generator=fake_response_generator,
    )

    with pytest.raises(AnswerGenerationError, match="without citing"):
        service.answer_question("What is the answer?")


def test_rag_service_rejects_invalid_json(sample_chunk):
    service = RAGService(
        retriever=FakeRetriever([sample_chunk]),
        response_generator=lambda **kwargs: "This is not JSON.",
    )

    with pytest.raises(AnswerGenerationError, match="invalid structured"):
        service.answer_question("What is the answer?")


def test_rag_service_rejects_empty_question():
    service = RAGService(
        retriever=FakeRetriever([]),
    )

    with pytest.raises(ValueError, match="Question cannot be empty"):
        service.answer_question(" ")
