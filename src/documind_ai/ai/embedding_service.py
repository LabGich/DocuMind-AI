import math
from collections.abc import Sequence

from google import genai
from google.genai import types

from documind_ai.ai.exceptions import (
    EmbeddingConfigurationError,
    EmbeddingGenerationError
)
from documind_ai.core.config import get_settings


class EmbeddingService:
    """Generate normalized text embeddings using Gemini."""


    # Why inject the client?
    # allows us to pass a fake Gemini client during unit tests
    # tests won't consume API quota or depend on network availability
    def __init__(self, client=None):
        self.settings = get_settings()

        if not self.settings.gemini_api_key:
            raise EmbeddingConfigurationError(
                "GEMINI_API_KEY is not configured."
            )

        self.model = self.settings.gemini_embedding_model
        self.dimension = self.settings.embedding_dimension
        self.batch_size = 16

        self.client = client or genai.Client(
            api_key=self.settings.gemini_api_key
        )

    # Why normalize the vectors?
    # The 768-dimensional output is shorter than the model's default 3072 dimensions
    # Google's documentation specifies normalization for reduced-dimensional outputs from gemini-embedding-001
    @staticmethod
    def _normalize(vector: Sequence[float]) -> list[float]:
        """Apply L2 normalization to an embedding vector."""

        magnitude = math.sqrt(sum(value * value for value in vector))

        if magnitude == 0:
            raise EmbeddingGenerationError(
                "Gemini returned a zero-magnitude embedding."
            )

        return [value / magnitude for value in vector]

    # Why batch the input?
    # Instead of making e.g 74 separate network calls
    # we'll make five requests for 74 chunks (four batches of 16 and one batch of 10)
    def _embed_batch(
        self,
        texts: Sequence[str],
        task_type: str,
    ) -> list[list[float]]:
        """Generate embeddings for one batch of text."""

        try:
            response = self.client.models.embed_content(
                model=self.model,
                contents=list(texts),
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.dimension,
                ),
            )

            if not response.embeddings:
                raise EmbeddingGenerationError(
                    "Gemini returned no embeddings."
                )

            vectors = []

            for item in response.embeddings:
                if not item.values:
                    raise EmbeddingGenerationError(
                        "Gemini returned an empty embedding."
                    )

                if len(item.values) != self.dimension:
                    raise EmbeddingGenerationError(
                        "Unexpected embedding dimension: "
                        f"expected {self.dimension}, "
                        f"received {len(item.values)}."
                    )

                vectors.append(self._normalize(item.values))

            if len(vectors) != len(texts):
                raise EmbeddingGenerationError(
                    "The number of returned embeddings does not "
                    "match the number of input texts."
                )

            return vectors

        except EmbeddingGenerationError:
            raise
        except Exception as exc:
            raise EmbeddingGenerationError(
                "Gemini embedding generation failed."
            ) from exc

    def embed_documents(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        """Generate document embeddings using RETRIEVAL_DOCUMENT."""

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError(
                "Document texts must not contain empty strings."
            )

        embeddings = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]

            embeddings.extend(
                self._embed_batch(
                    batch,
                    task_type="RETRIEVAL_DOCUMENT",
                )
            )

        return embeddings

    def embed_query(self, text: str) -> list[float]:
        """Generate a query embedding using RETRIEVAL_QUERY."""

        if not text.strip():
            raise ValueError("Query text cannot be empty.")

        vectors = self._embed_batch(
            [text],
            task_type="RETRIEVAL_QUERY",
        )

        return vectors[0]