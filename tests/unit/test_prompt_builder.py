import pytest

from documind_ai.rag.context_builder import ContextBuilder
from documind_ai.rag.exceptions import PromptBuildingError
from documind_ai.rag.prompt_builder import PromptBuilder
from documind_ai.schemas.document import RetrievedChunk


def test_prompt_builder_includes_question_and_evidence():
    chunk = RetrievedChunk(
        chunk_id="chunk-001",
        document_id="document-001",
        chunk_index=0,
        page_number=4,
        text="Nexus provides integration infrastructure.",
        distance=0.2,
    )

    context = ContextBuilder().build([chunk])

    prompt = PromptBuilder().build(
        question="What does Nexus provide?",
        context=context,
    )

    assert "What does Nexus provide?" in prompt
    assert "Nexus provides integration infrastructure." in prompt
    assert "chunk-001" in prompt


def test_prompt_builder_rejects_empty_question():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        PromptBuilder().build(
            question=" ",
            context=ContextBuilder().build([]),
        )


def test_prompt_builder_rejects_empty_context():
    with pytest.raises(PromptBuildingError):
        PromptBuilder().build(
            question="What does Nexus do?",
            context=ContextBuilder().build([]),
        )
