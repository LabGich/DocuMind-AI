from documind_ai.core.exceptions import VectorStoreError


class ChromaStoreError(VectorStoreError):
    """Base exception for ChromaDB operations."""

class VectorDimensionMismatchError(ChromaStoreError):
    """Raised when vectors have an unexpected direction."""
    