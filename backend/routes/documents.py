from fastapi import APIRouter, File, HTTPException, UploadFile, status

from documind_ai.documents.document_manager import ingest_pdf
from documind_ai.documents.pdf_processor import (
    EncryptedPDFError,
    InvalidPDFError,
    NoExtractableTextError,
)

router = APIRouter()

MAX_UPLOAD_SIZE = 20 * 1024 * 1024  # 20 MB


@router.post("/upload", status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...)) -> dict:
    """
    Upload a PDF, extract its text and create document chunks.
    """
    try:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only PDF files are supported.",
            )

        pdf_bytes = await file.read(MAX_UPLOAD_SIZE + 1)

        if len(pdf_bytes) > MAX_UPLOAD_SIZE:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="The PDF exceeds the 20 MB upload limit.",
            )

        if b"%PDF-" not in pdf_bytes[:1024]:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="The uploaded file does not have a valid PDF header.",
            )

        result = ingest_pdf(
            pdf_bytes=pdf_bytes,
            filename=file.filename,
        )

        return {
            "message": "Document uploaded and processed successfully.",
            "document": result,
        }

    except EncryptedPDFError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except InvalidPDFError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    except NoExtractableTextError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    finally:
        await file.close()
