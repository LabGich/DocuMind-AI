import httpx
import pytest

from frontend.api_client import APIClient, APIClientError


@pytest.fixture
def api_client():
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={"status": "healthy"},
        )
    )

    http_client = httpx.Client(
        base_url="http://testserver",
        transport=transport,
    )

    client = APIClient(
        base_url="http://testserver",
        client=http_client,
    )

    yield client

    client.close()


def test_health_check(api_client):
    result = api_client.health_check()

    assert result == {"status": "healthy"}


def test_list_documents():
    def handler(request):
        assert request.method == "GET"
        assert request.url.path == "/api/v1/documents"

        return httpx.Response(
            200,
            json={
                "documents": [],
                "count": 0,
            },
        )

    http_client = httpx.Client(
        base_url="http://testserver",
        transport=httpx.MockTransport(handler),
    )

    client = APIClient(
        base_url="http://testserver",
        client=http_client,
    )

    try:
        result = client.list_documents()

        assert result["documents"] == []
        assert result["count"] == 0
    finally:
        client.close()


def test_upload_document():
    def handler(request):
        assert request.method == "POST"
        assert request.url.path == "/api/v1/documents/upload"

        assert b"example.pdf" in request.content
        assert b"%PDF-" in request.content

        return httpx.Response(
            201,
            json={
                "message": "Document uploaded successfully.",
                "document": {
                    "document_id": "test-document",
                    "filename": "example.pdf",
                },
            },
        )

    http_client = httpx.Client(
        base_url="http://testserver",
        transport=httpx.MockTransport(handler),
    )

    client = APIClient(
        base_url="http://testserver",
        client=http_client,
    )

    try:
        result = client.upload_document(
            filename="example.pdf",
            content=b"%PDF-example-content",
        )

        assert result["document"]["document_id"] == "test-document"
    finally:
        client.close()


def test_ask_question():
    def handler(request):
        assert request.method == "POST"
        assert request.url.path == "/api/v1/ask"

        payload = request.read()

        assert b"What does Nexus do?" in payload

        return httpx.Response(
            200,
            json={
                "question": "What does Nexus do?",
                "answer": "Nexus provides integration infrastructure.",
                "sources": [],
                "insufficient_information": False,
            },
        )

    http_client = httpx.Client(
        base_url="http://testserver",
        transport=httpx.MockTransport(handler),
    )

    client = APIClient(
        base_url="http://testserver",
        client=http_client,
    )

    try:
        result = client.ask_question(question="What does Nexus do?")

        assert result["answer"] == ("Nexus provides integration infrastructure.")
    finally:
        client.close()


def test_backend_http_error():
    def handler(request):
        return httpx.Response(
            404,
            json={"detail": "Document not found."},
        )

    http_client = httpx.Client(
        base_url="http://testserver",
        transport=httpx.MockTransport(handler),
    )

    client = APIClient(
        base_url="http://testserver",
        client=http_client,
    )

    try:
        with pytest.raises(APIClientError) as exc_info:
            client.get_document("missing-document")

        assert exc_info.value.status_code == 404
        assert str(exc_info.value) == "Document not found."
    finally:
        client.close()


def test_backend_connection_error():
    def handler(request):
        raise httpx.ConnectError(
            "Connection refused",
            request=request,
        )

    http_client = httpx.Client(
        base_url="http://testserver",
        transport=httpx.MockTransport(handler),
    )

    client = APIClient(
        base_url="http://testserver",
        client=http_client,
    )

    try:
        with pytest.raises(APIClientError) as exc_info:
            client.health_check()

        assert exc_info.value.status_code is None
        assert "Check that the backend is running" in str(exc_info.value)
    finally:
        client.close()
