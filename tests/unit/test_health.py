from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_home_endpoint() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["application"] == "DocuMind AI"


def test_health_endpoint() -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
