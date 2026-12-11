# this file contains validated, reusable application-shared schemas

from pydantic import BaseModel, ConfigDict, Field


# what we expect Gemini to return
class LLMAnswerPayload(BaseModel):
    """Structured response expected from the language model."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    insufficient_information: bool = False


# built by python code from actual retrieved chunks
class SourceReference(BaseModel):
    """A verifiable reference to an original retrieved document chunk."""

    model_config = ConfigDict(frozen=True)

    document_id: str
    chunk_id: str
    page_number: int = Field(ge=1)
    excerpt: str = Field(min_length=1)


# what our application returns to the user
class RAGAnswer(BaseModel):
    """Final answer returned by the RAG application service."""

    model_config = ConfigDict(frozen=True)

    question: str
    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
    insufficient_information: bool = False
