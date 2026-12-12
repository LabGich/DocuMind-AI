
"""Translate application exceptions into safe HTTP responses."""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from documind_ai.ai.exceptions import EmbeddingError
from documind_ai.core.exceptions import (
    AIServiceError,
    DocuMindError,
    RetrievalError,
    VectorStoreError,
)
from documind_ai.documents.exceptions import (
    DocumentNotFoundError,
    EncryptedPDFError,
    InvalidPDFError,
    NoExtractableTextError,
    PDFProcessingError,
    ProcessedDocumentError,
)

logger = logging.getLogger(__name__)


async def document_not_found_handler(
    request: Request,
    exc: DocumentNotFoundError,
) -> JSONResponse:
    return JSONResponse(
        status_code=404,
        content={"detail": str(exc)},
    )


async def invalid_pdf_handler(
    request: Request,
    exc: PDFProcessingError,
) -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={"detail": str(exc)},
    )


async def no_extractable_text_handler(
    request: Request,
    exc: NoExtractableTextError,
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={"detail": str(exc)},
    )


async def processed_document_handler(
    request: Request,
    exc: ProcessedDocumentError,
) -> JSONResponse:
    logger.error(
        "Processed document error: %s",
        exc,
        exc_info=(type(exc), exc, exc.__traceback__),
    )

    return JSONResponse(
        status_code=500,
        content={"detail": "The stored document could not be processed."},
    )


async def service_unavailable_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    logger.error(
        "Application service failure: %s",
        exc,
        exc_info=(type(exc), exc, exc.__traceback__),
    )

    return JSONResponse(
        status_code=503,
        content={
            "detail": (
                "A required application service is temporarily unavailable."
            )
        },
    )


async def application_error_handler(
    request: Request,
    exc: DocuMindError,
) -> JSONResponse:
    logger.error(
        "Unhandled application error: %s",
        exc,
        exc_info=(type(exc), exc, exc.__traceback__),
    )

    return JSONResponse(
        status_code=500,
        content={"detail": "An internal application error occurred."},
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register application exception-to-HTTP mappings."""

    app.add_exception_handler(
        DocumentNotFoundError,
        document_not_found_handler,
    )

    app.add_exception_handler(
        NoExtractableTextError,
        no_extractable_text_handler,
    )

    app.add_exception_handler(
        ProcessedDocumentError,
        processed_document_handler,
    )

    app.add_exception_handler(
        PDFProcessingError,
        invalid_pdf_handler,
    )

    app.add_exception_handler(
        EmbeddingError,
        service_unavailable_handler,
    )

    app.add_exception_handler(
        AIServiceError,
        service_unavailable_handler,
    )

    app.add_exception_handler(
        VectorStoreError,
        service_unavailable_handler,
    )

    app.add_exception_handler(
        RetrievalError,
        service_unavailable_handler,
    )

    app.add_exception_handler(
        DocuMindError,
        application_error_handler,
    )
