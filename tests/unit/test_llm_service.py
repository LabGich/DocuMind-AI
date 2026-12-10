from types import SimpleNamespace

import pytest

from documind_ai.ai import llm_service


class FakeCompletions:
    def create(self, **kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="A PDF is a file format used to present documents."
                    )
                )
            ]
        )


class FakeChat:
    def __init__(self):
        self.completions = FakeCompletions()


class FakeOpenAI:
    def __init__(self, api_key, base_url, **kwargs):
        self.api_key = api_key
        self.base_url = base_url
        self.configuration = kwargs
        self.chat = FakeChat()


def test_generate_response(monkeypatch):
    settings = SimpleNamespace(
        gemini_api_key="test-key",
        gemini_model="test-model",
    )

    monkeypatch.setattr(llm_service, "get_settings", lambda: settings)
    monkeypatch.setattr(llm_service, "OpenAI", FakeOpenAI)

    result = llm_service.generate_response("Explain a PDF.")

    assert result == "A PDF is a file format used to present documents."


def test_generate_response_rejects_empty_prompt():
    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        llm_service.generate_response("   ")
