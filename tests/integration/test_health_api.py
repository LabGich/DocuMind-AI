
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.routes import health


app = FastAPI()
app.include_router(health.router, prefix="/api/v1")
client = TestClient(app)


def test_health_endpoint():
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "application": "DocuMind AI",
    }


def test_liveness_endpoint():
    response = client.get("/api/v1/health/live")

    assert response.status_code == 200
    assert response.json()["status"] == "alive"


def test_readiness_endpoint_success(monkeypatch):
    class FakeChromaStore:
        def count(self):
            return 71

    monkeypatch.setattr(
        health,
        "get_settings",
        lambda: object(),
    )
    monkeypatch.setattr(
        health,
        "ChromaStore",
        FakeChromaStore,
    )

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 200
    assert response.json()["status"] == "ready"
    assert response.json()["checks"] == {
        "configuration": "ok",
        "vector_store": "ok",
    }


def test_readiness_endpoint_configuration_failure(monkeypatch):
    def fail_configuration():
        raise ValueError("Invalid configuration")

    monkeypatch.setattr(
        health,
        "get_settings",
        fail_configuration,
    )

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert response.json()["checks"] == {
        "configuration": "unavailable",
        "vector_store": "not_checked",
    }


def test_readiness_endpoint_vector_store_failure(monkeypatch):
    class FakeChromaStore:
        def count(self):
            raise RuntimeError("Database unavailable")

    monkeypatch.setattr(
        health,
        "get_settings",
        lambda: object(),
    )
    monkeypatch.setattr(
        health,
        "ChromaStore",
        FakeChromaStore,
    )

    response = client.get("/api/v1/health/ready")

    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert response.json()["checks"] == {
        "configuration": "ok",
        "vector_store": "unavailable",
    }
