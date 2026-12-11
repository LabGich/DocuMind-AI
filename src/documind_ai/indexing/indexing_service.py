
"""Application service for indexing processed documents."""

from pydantic import ValidationError

from documind_ai.ai.embedding_service import EmbeddingService
from documind_ai.documents.document_manager import load_processed_document
from documind_ai.schemas.document import DocumentChunk
from documind_ai.vector_store.chroma_store import ChromaStore


class IndexingService:
    """Coordinate document embedding and vector storage."""

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: ChromaStore | None = None,
    ):
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or ChromaStore()

    def index_document(self, document_id: str) -> dict:
        """Generate and store embeddings for a processed document."""

        payload = load_processed_document(document_id)

        try:
            chunks = [
                DocumentChunk.model_validate(item)
                for item in payload.get("chunks", [])
            ]

        except (ValidationError, TypeError) as exc:
            from documind_ai.documents.exceptions import ProcessedDocumentError

            raise ProcessedDocumentError(
                "The document contains invalid processed chunks."
            ) from exc

        if not chunks:
            from documind_ai.documents.exceptions import ProcessedDocumentError

            raise ProcessedDocumentError(
                "The document contains no chunks to index."
            )

        embeddings = self.embedding_service.embed_documents(
            [chunk.text for chunk in chunks]
        )

        stored_count = self.vector_store.replace_document_chunks(
            document_id=document_id,
            chunks=chunks,
            embeddings=embeddings,
        )

        return {
            "document_id": document_id,
            "chunk_count": len(chunks),
            "stored_count": stored_count,
            "total_vectors": self.vector_store.count(),
        }
