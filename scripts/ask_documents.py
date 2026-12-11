# Before connecting RAG to FastAPI
# let's prove the entire pipeline works independently


import argparse

from documind_ai.rag.rag_service import RAGService


def main():
    parser = argparse.ArgumentParser(
        description="Ask questions about indexed documents."
    )

    parser.add_argument(
        "--question",
        required=True,
        help="Question to ask about the indexed documents.",
    )

    parser.add_argument(
        "--document-id",
        default=None,
        help="Optional document ID to restrict the search.",
    )

    parser.add_argument(
        "--results",
        type=int,
        default=5,
        help="Number of relevant chunks to retrieve.",
    )

    args = parser.parse_args()

    service = RAGService()

    result = service.answer_question(
        question=args.question,
        n_results=args.results,
        document_id=args.document_id,
    )

    print("\n" + "=" * 70)
    print("DOCUMIND AI")
    print("=" * 70)

    print("\nQUESTION")
    print(result.question)

    print("\nANSWER")
    print(result.answer)

    print("\nSOURCES")

    if not result.sources:
        print("No supporting sources found.")
    else:
        for source in result.sources:
            print(f"\nDocument: {source.document_id}")
            print(f"Page: {source.page_number}")
            print(f"Chunk: {source.chunk_id}")
            print(f"Excerpt: {source.excerpt}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
