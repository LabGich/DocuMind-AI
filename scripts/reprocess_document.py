
import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from documind_ai.documents.pdf_processor import extract_pages
from documind_ai.documents.text_chunker import chunk_text, clean_text
from documind_ai.schemas.document import DocumentChunk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def reprocess_document(
    document_id: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> dict:
    """Rebuild processed chunks while preserving the existing document ID."""

    pdf_path = UPLOAD_DIR / f"{document_id}.pdf"
    json_path = PROCESSED_DIR / f"{document_id}.json"

    if not pdf_path.exists():
        raise FileNotFoundError(f"Original PDF not found: {pdf_path}")

    if not json_path.exists():
        raise FileNotFoundError(f"Processed document not found: {json_path}")

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap.")

    with json_path.open("r", encoding="utf-8") as file:
        previous_payload = json.load(file)

    if previous_payload.get("document_id") != document_id:
        raise ValueError("Document ID does not match the processed file.")

    pdf_bytes = pdf_path.read_bytes()
    pages = extract_pages(pdf_bytes)

    document_chunks = []

    for page in pages:
        cleaned_page_text = clean_text(page.text)

        page_chunks = chunk_text(
            text=cleaned_page_text,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for chunk in page_chunks:
            global_index = len(document_chunks)

            document_chunks.append(
                DocumentChunk(
                    chunk_id=f"{document_id}_{global_index}",
                    chunk_index=global_index,
                    page_number=page.page_number,
                    text=chunk.text,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                )
            )

    if not document_chunks:
        raise ValueError("The document did not produce any text chunks.")

    updated_payload = {
        **previous_payload,
        "document_id": document_id,
        "created_at": datetime.now(UTC).isoformat(),
        "page_count": len(pages),
        "chunk_count": len(document_chunks),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "chunks": [chunk.model_dump() for chunk in document_chunks],
    }

    temporary_path = json_path.with_suffix(".tmp")

    try:
        temporary_path.write_text(
            json.dumps(updated_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(json_path)
    except OSError:
        temporary_path.unlink(missing_ok=True)
        raise

    print(f"Document ID: {document_id}")
    print(f"Pages processed: {len(pages)}")
    print(f"New chunks: {len(document_chunks)}")
    print(f"Processed file: {json_path}")

    return updated_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Reprocess an existing PDF without changing its document ID."
    )

    parser.add_argument("--document-id", required=True)
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=150)

    args = parser.parse_args()

    reprocess_document(
        document_id=args.document_id,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
