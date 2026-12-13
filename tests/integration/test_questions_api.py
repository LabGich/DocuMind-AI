import pytest
from fastapi.testclient import TestClient

from backend.dependencies.services import get_rag_service
from backend.main import app
from documind_ai.schemas.rag import RAGAnswer, SourceReference


@pytest.fixture
def client():
    yield TestClient(app)
    app.dependency_overrides.clear()


class FakeRAGService:
    def __init__(self, result):
        self.result = result
        self.received_arguments = None

    def answer_question(self, question, n_results=5, document_id=None):
        self.received_arguments = {
            "question": question,
            "n_results": n_results,
            "document_id": document_id,
        }
        return self.result


def test_ask_documents_returns_grounded_answer(client):
    expected_answer = RAGAnswer(
        question="What does Nexus solve?",
        answer="Nexus addresses financial integration and reconciliation challenges.",
        sources=[
            SourceReference(
                document_id="test-document-001",
                chunk_id="chunk-001",
                page_number=3,
                excerpt="Nexus provides financial integration and reconciliation.",
            )
        ],
        insufficient_information=False,
    )

    fake_service = FakeRAGService(expected_answer)

    app.dependency_overrides[get_rag_service] = lambda: fake_service

    response = client.post(
        "/api/v1/ask",
        json={
            "question": "What does Nexus solve?",
            "n_results": 5,
            "document_id": "test-document-001",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["question"] == "What does Nexus solve?"
    assert data["answer"] == expected_answer.answer
    assert data["insufficient_information"] is False

    assert len(data["sources"]) == 1
    assert data["sources"][0]["page_number"] == 3
    assert data["sources"][0]["chunk_id"] == "chunk-001"

    assert fake_service.received_arguments == {
        "question": "What does Nexus solve?",
        "n_results": 5,
        "document_id": "test-document-001",
    }


def test_ask_documents_returns_abstention(client):
    expected_answer = RAGAnswer(
        question="Who founded Microsoft?",
        answer=(
            "I couldn't find sufficient information in the uploaded "
            "documents to answer this question."
        ),
        sources=[],
        insufficient_information=True,
    )

    fake_service = FakeRAGService(expected_answer)

    app.dependency_overrides[get_rag_service] = lambda: fake_service

    response = client.post(
        "/api/v1/ask",
        json={"question": "Who founded Microsoft?"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["insufficient_information"] is True
    assert data["sources"] == []
    assert "couldn't find sufficient information" in data["answer"]


def test_ask_documents_uses_default_retrieval_count(client):
    expected_answer = RAGAnswer(
        question="What is Nexus?",
        answer="Nexus is a financial integration platform.",
        sources=[],
        insufficient_information=True,
    )

    fake_service = FakeRAGService(expected_answer)

    app.dependency_overrides[get_rag_service] = lambda: fake_service

    response = client.post(
        "/api/v1/ask",
        json={"question": "What is Nexus?"},
    )

    assert response.status_code == 200
    assert fake_service.received_arguments["n_results"] == 5
    assert fake_service.received_arguments["document_id"] is None


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   "},
        {"question": "A question", "n_results": 0},
        {"question": "A question", "n_results": 21},
        {"question": "A question", "n_results": -1},
    ],
)
def test_ask_documents_rejects_invalid_requests(client, payload):
    response = client.post("/api/v1/ask", json=payload)

    assert response.status_code == 422
