
"""CLI for indexing an already processed document."""

import argparse

from documind_ai.indexing.indexing_service import IndexingService


def index_document(document_id: str) -> int:
    """Index a document and print the operation summary."""

    service = IndexingService()
    result = service.index_document(document_id)

    print(f"Document ID: {result['document_id']}")
    print(f"Chunks processed: {result['chunk_count']}")
    print(f"Chunks stored: {result['stored_count']}")
    print(f"Total vectors in ChromaDB: {result['total_vectors']}")

    return result["stored_count"]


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
