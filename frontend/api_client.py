"""HTTP client for communicating with the DocuMind AI backend."""

from typing import Any

import httpx

from frontend.config import get_frontend_settings


class APIClientError(Exception):
    """Raised when communication with the backend fails."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code


class APIClient:
    """Client for the DocuMind AI HTTP API."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout: float | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        settings = get_frontend_settings()

        self.base_url = (base_url or settings.backend_base_url).rstrip("/")

        self.timeout = timeout or settings.api_timeout

        self.client = client or httpx.Client(
            base_url=self.base_url,
            timeout=self.timeout,
        )

    def close(self) -> None:
        """Close the underlying HTTP client."""

        self.client.close()

    def _request(
        self,
        method: str,
        endpoint: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Send an HTTP request and handle backend errors."""

        try:
            response = self.client.request(
                method,
                endpoint,
                **kwargs,
            )

        except httpx.RequestError as exc:
            raise APIClientError(
                "Could not connect to the DocuMind AI backend. "
                "Check that the backend is running."
            ) from exc

        if not response.is_success:
            try:
                payload = response.json()
                detail = payload.get("detail", response.text)

                if not isinstance(detail, str):
                    detail = str(detail)

            except ValueError:
                detail = response.text or "Unknown backend error."

            raise APIClientError(
                detail,
                status_code=response.status_code,
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise APIClientError(
                "The backend returned an invalid JSON response.",
                status_code=response.status_code,
            ) from exc

        if not isinstance(payload, dict):
            raise APIClientError(
                "The backend returned an unexpected response format.",
                status_code=response.status_code,
            )

        return payload

    def health_check(self) -> dict[str, Any]:
        """Check backend availability."""

        return self._request(
            "GET",
            "/api/v1/health",
        )

    def list_documents(self) -> dict[str, Any]:
        """Retrieve all uploaded document metadata."""

        return self._request(
            "GET",
            "/api/v1/documents",
        )

    def get_document(
        self,
        document_id: str,
    ) -> dict[str, Any]:
        """Retrieve metadata for an individual document."""

        return self._request(
            "GET",
            f"/api/v1/documents/{document_id}",
        )

    def upload_document(
        self,
        filename: str,
        content: bytes,
        content_type: str = "application/pdf",
    ) -> dict[str, Any]:
        """Upload a PDF document."""

        return self._request(
            "POST",
            "/api/v1/documents/upload",
            files={
                "file": (
                    filename,
                    content,
                    content_type,
                )
            },
        )

    def index_document(
        self,
        document_id: str,
    ) -> dict[str, Any]:
        """Generate and store document embeddings."""

        return self._request(
            "POST",
            f"/api/v1/documents/{document_id}/index",
        )

    def ask_question(
        self,
        question: str,
        n_results: int = 5,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        """Submit a question to the RAG API."""

        payload = {
            "question": question,
            "n_results": n_results,
            "document_id": document_id,
        }

        return self._request(
            "POST",
            "/api/v1/ask",
            json=payload,
        )
