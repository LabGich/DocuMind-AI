
from dataclasses import dataclass

from documind_ai.rag.exceptions import ContextBuildingError
from documind_ai.schemas.document import RetrievedChunk


@dataclass(frozen=True)
class EvidenceContext:
    """Prepared context and the exact chunks used to construct it."""

    text: str
    chunks: tuple[RetrievedChunk, ...]


class ContextBuilder:
    """Prepare retrieved chunks as clearly labelled evidence."""

    def build(
        self,
        chunks: list[RetrievedChunk],
    ) -> EvidenceContext:
        if not chunks:
            return EvidenceContext(text="", chunks=())

        try:
            # A chunk should appear only once in the evidence.
            unique_chunks = {}
            for chunk in chunks:
                unique_chunks.setdefault(
                    (chunk.document_id, chunk.chunk_id),
                    chunk,
                )

            evidence_parts = []

            for index, chunk in enumerate(unique_chunks.values(), start=1):
                evidence_parts.append(
                    f"""[EVIDENCE {index}]
                        Document ID: {chunk.document_id}
                        Chunk ID: {chunk.chunk_id}
                        Page: {chunk.page_number}
                        Content:
                        {chunk.text}
                    """
                )

            return EvidenceContext(
                text="\n".join(evidence_parts),
                chunks=tuple(unique_chunks.values()),
            )

        except Exception as exc:
            raise ContextBuildingError(
                "Failed to construct document evidence."
            ) from exc
