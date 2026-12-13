import pytest

from frontend.config import get_frontend_settings


@pytest.fixture(autouse=True)
def clear_settings_cache():
    get_frontend_settings.cache_clear()
    yield
    get_frontend_settings.cache_clear()


def test_default_frontend_settings(monkeypatch):
    monkeypatch.delenv("DOCUMIND_API_URL", raising=False)
    monkeypatch.delenv("DOCUMIND_API_TIMEOUT", raising=False)

    settings = get_frontend_settings()

    assert settings.backend_base_url == "http://127.0.0.1:8000"
    assert settings.api_timeout == 30.0


def test_custom_frontend_settings(monkeypatch):
    monkeypatch.setenv(
        "DOCUMIND_API_URL",
        "https://api.example.com/",
    )
    monkeypatch.setenv("DOCUMIND_API_TIMEOUT", "60")

    settings = get_frontend_settings()

    assert settings.backend_base_url == "https://api.example.com"
    assert settings.api_timeout == 60.0


def test_invalid_backend_url(monkeypatch):
    monkeypatch.setenv(
        "DOCUMIND_API_URL",
        "ftp://example.com",
    )

    with pytest.raises(ValueError, match="valid HTTP or HTTPS URL"):
        get_frontend_settings()


def test_invalid_timeout(monkeypatch):
    monkeypatch.setenv("DOCUMIND_API_TIMEOUT", "invalid")

    with pytest.raises(ValueError, match="valid number"):
        get_frontend_settings()


def test_non_positive_timeout(monkeypatch):
    monkeypatch.setenv("DOCUMIND_API_TIMEOUT", "0")

    with pytest.raises(ValueError, match="greater than zero"):
        get_frontend_settings()
