from documind_ai.core.exceptions import AIServiceError


class EmbeddingError(AIServiceError):
    """Base exception for embedding operations."""


class EmbeddingConfigurationError(EmbeddingError):
    """Raised when embedding configuration is invalid."""


class EmbeddingGenerationError(EmbeddingError):
    """Raised when Gemini cannot generate embeddings."""
