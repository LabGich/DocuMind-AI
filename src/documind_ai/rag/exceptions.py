from documind_ai.core.exceptions import AIServiceError, RetrievalError


class RAGError(AIServiceError):
    """Base exception for RAG operations."""

class RetrieverError(RetrievalError):
    """Raised when semantic document retrieval fails."""

class ContextBuildingError(RAGError):
    """Raised when retrieved evidence cannot be prepared."""

class PromptBuildingError(RAGError):
    """Raised when the RAG prompt cannot be constructed."""

class AnswerGenerationError(RAGError):
    """Raised when the model returns an invalid or unusable answer."""
    