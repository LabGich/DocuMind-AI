# This script connects the 2 independent services: embedding and chroma store
# It loads a document that has already been processed (dat/processed)
# - generate embeddings for its chunks, and persist them in ChromaDB


import argparse
import json
from pathlib import Path

from documind_ai.ai.embedding_service import EmbeddingService
from documind_ai.schemas.document import DocumentChunk
from documind_ai.vector_store.chroma_store import ChromaStore


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def index_document(document_id: str) -> int:
    processed_path = PROCESSED_DIR / f"{document_id}.json"

    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed document not found: {processed_path}"
        )

    with processed_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    chunks = [
        DocumentChunk.model_validate(item)
        for item in payload["chunks"]
    ]

    if not chunks:
        raise ValueError("The document contains no chunks to index.")

    embedding_service = EmbeddingService()
    vector_store = ChromaStore()

    embeddings = embedding_service.embed_documents(
        [chunk.text for chunk in chunks]
    )

    stored_count = vector_store.add_document_chunks(
        document_id=document_id,
        chunks=chunks,
        embeddings=embeddings,
    )

    print(f"Document ID: {document_id}")
    print(f"Chunks processed: {len(chunks)}")
    print(f"Chunks stored: {stored_count}")
    print(f"Total vectors in ChromaDB: {vector_store.count()}")

    return stored_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate and store document embeddings."
    )

    parser.add_argument(
        "--document-id",
        required=True,
        help="ID of the previously processed document.",
    )

    args = parser.parse_args()

    index_document(args.document_id)
