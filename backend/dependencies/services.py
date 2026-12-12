
"""FastAPI dependencies for application services."""

from documind_ai.indexing.indexing_service import IndexingService
from documind_ai.rag.rag_service import RAGService


def get_indexing_service() -> IndexingService:
    """Provide the document indexing application service."""

    return IndexingService()


def get_rag_service() -> RAGService:
    """Provide the RAG application service."""

    return RAGService()
