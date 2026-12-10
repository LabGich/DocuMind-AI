
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from documind_ai.documents.pdf_processor import extract_pages
from documind_ai.documents.text_chunker import chunk_text, clean_text


PROJECT_ROOT = Path(__file__).resolve().parents[3]

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    chunk_index: int
    page_number: int
    text: str
    char_start: int
    char_end: int


def ingest_pdf(
    pdf_bytes: bytes,
    filename: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> dict:
    """
    Extract, clean, chunk and persist a PDF document.

    The original PDF and its processed chunk metadata are
    stored separately.
    """
    if not filename or not filename.strip():
        raise ValueError("A document filename is required.")

    document_id = str(uuid4())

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

    result = {
        "document_id": document_id,
        "filename": filename,
        "created_at": datetime.now(UTC).isoformat(),
        "page_count": len(pages),
        "chunk_count": len(document_chunks),
        "chunk_size": chunk_size,
        "overlap": overlap,
        "chunks": [asdict(chunk) for chunk in document_chunks],
    }

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    pdf_path = UPLOAD_DIR / f"{document_id}.pdf"
    json_path = PROCESSED_DIR / f"{document_id}.json"

    try:
        pdf_path.write_bytes(pdf_bytes)

        json_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    except OSError:
        pdf_path.unlink(missing_ok=True)
        json_path.unlink(missing_ok=True)
        raise

    return result
