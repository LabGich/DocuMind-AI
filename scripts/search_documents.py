# Semantic search script
# This is our first working semantic retrieval workflow.

# For example, the user could ask:
# What problem does {uploaded pdf} solve in financial reconciliation?


import argparse

from documind_ai.ai.embedding_service import EmbeddingService
from documind_ai.vector_store.chroma_store import ChromaStore


def search_documents(
    question: str,
    document_id: str | None = None,
    limit: int = 5,
) -> None:
    embedding_service = EmbeddingService()
    vector_store = ChromaStore()

    query_embedding = embedding_service.embed_query(question)

    results = vector_store.search(
        query_embedding=query_embedding,
        n_results=limit,
        document_id=document_id,
    )

    if not results:
        print("No matching document chunks were found.")
        return

    print(f"\nQuestion: {question}\n")

    for index, result in enumerate(results, start=1):
        print("=" * 70)
        print(f"Result: {index}")
        print(f"Document: {result.document_id}")
        print(f"Page: {result.page_number}")
        print(f"Distance: {result.distance:.4f}")
        print("\nContent:")
        print(result.text)
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Search indexed documents semantically."
    )

    parser.add_argument(
        "--question",
        required=True,
        help="Natural-language question to search for.",
    )

    parser.add_argument(
        "--document-id",
        default=None,
        help="Optional document ID to restrict the search.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Maximum number of results.",
    )

    args = parser.parse_args()

    search_documents(
        question=args.question,
        document_id=args.document_id,
        limit=args.limit,
    )
