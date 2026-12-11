
from documind_ai.ai.embedding_service import EmbeddingService
from documind_ai.rag.exceptions import RetrieverError
from documind_ai.schemas.document import RetrievedChunk
from documind_ai.vector_store.chroma_store import ChromaStore


class Retriever:
    """Retrieve relevant document chunks for a user question."""

    # The constructor supports dependency injection
    # In production, it creates the real services
    # In unit tests, we can pass fake services and avoid Gemini API calls and ChromaDB dependencies
    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: ChromaStore | None = None,
    ):
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or ChromaStore()

    def retrieve(
        self,
        question: str,
        n_results: int = 5,
        document_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Embed a question and retrieve its most relevant chunks."""

        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        if n_results < 1:
            raise ValueError("n_results must be at least 1.")

        try:
            query_embedding = self.embedding_service.embed_query(question)

            return self.vector_store.search(
                query_embedding=query_embedding,
                n_results=n_results,
                document_id=document_id,
            )

        except Exception as exc:
            raise RetrieverError(
                "Failed to retrieve relevant document chunks."
            ) from exc
