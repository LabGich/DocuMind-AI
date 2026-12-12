
"""Pydantic schemas defining the DocuMind AI HTTP API contracts."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from documind_ai.schemas.rag import SourceReference


class APIResponse(BaseModel):
    """Base configuration for API response models."""

    model_config = ConfigDict(from_attributes=True)


class DocumentMetadataResponse(APIResponse):
    """Public metadata for a processed document."""

    document_id: str
    filename: str
    created_at: datetime
    page_count: int = Field(ge=1)
    chunk_count: int = Field(ge=1)
    chunk_size: int = Field(ge=1)
    overlap: int = Field(ge=0)


class DocumentUploadResponse(APIResponse):
    """Response returned after a successful PDF upload."""

    message: str
    document: DocumentMetadataResponse


class DocumentListResponse(APIResponse):
    """Response containing all processed document metadata."""

    documents: list[DocumentMetadataResponse]
    count: int = Field(ge=0)


class IndexDocumentResponse(APIResponse):
    """Response returned after document indexing."""

    document_id: str
    chunk_count: int = Field(ge=0)
    stored_count: int = Field(ge=0)
    total_vectors: int = Field(ge=0)


class AskRequest(BaseModel):
    """Question submitted to the document intelligence API."""

    question: str = Field(min_length=1, max_length=10_000)
    n_results: int = Field(default=5, ge=1, le=20)
    document_id: str | None = None

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question cannot contain only whitespace.")

        return value.strip()
    

class AskResponse(APIResponse):
    """Grounded answer returned by the RAG application."""

    question: str
    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
    insufficient_information: bool = False
