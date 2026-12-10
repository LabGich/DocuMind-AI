# foundational shared base exceptions


class DocuMindError(Exception):
    """Base exception for all application-specific errors."""


class DocumentError(DocuMindError):
    """Base exception for document related errors."""


class AIServiceError(DocuMindError):
    """Base exception for AI service errors."""


class VectorStoreError(DocuMindError):
    """Base exception for vector database errors."""


class RetrievalError(DocuMindError):
    """Base exception for document retrieval errors."""
