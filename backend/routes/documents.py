"""Document management API routes."""

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from backend.dependencies.services import get_indexing_service
from documind_ai.documents import document_manager
from documind_ai.indexing.indexing_service import IndexingService
from documind_ai.schemas.api import (
    DocumentListResponse,
    DocumentMetadataResponse,
    DocumentUploadResponse,
    IndexDocumentResponse,
)

router = APIRouter()

MAX_UPLOAD_SIZE = 20 * 1024 * 1024  # 20 MB


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(file: UploadFile = File(...)) -> DocumentUploadResponse:
    """Upload a PDF, extract its text and create document chunks."""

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

        result = document_manager.ingest_pdf(
            pdf_bytes=pdf_bytes,
            filename=file.filename,
        )

        return DocumentUploadResponse(
            message="Document uploaded and processed successfully.",
            document=DocumentMetadataResponse.model_validate(result),
        )

    finally:
        await file.close()


@router.get(
    "",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
)
async def list_uploaded_documents() -> DocumentListResponse:
    """Return metadata for all successfully processed documents."""

    documents = document_manager.list_documents()

    return DocumentListResponse(
        documents=[
            DocumentMetadataResponse.model_validate(document) for document in documents
        ],
        count=len(documents),
    )


@router.get(
    "/{document_id}",
    response_model=DocumentMetadataResponse,
    status_code=status.HTTP_200_OK,
)
async def get_uploaded_document(document_id: str) -> DocumentMetadataResponse:
    """Return metadata for one processed document."""

    document = document_manager.get_document(document_id)

    return DocumentMetadataResponse.model_validate(document)


@router.post(
    "/{document_id}/index",
    response_model=IndexDocumentResponse,
    status_code=status.HTTP_200_OK,
)
async def index_uploaded_document(
    document_id: str,
    indexing_service: IndexingService = Depends(get_indexing_service),
) -> IndexDocumentResponse:
    """Generate embeddings and store a document's chunks in ChromaDB."""

    result = indexing_service.index_document(document_id)

    return IndexDocumentResponse.model_validate(result)
