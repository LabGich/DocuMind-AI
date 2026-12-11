# document specific exceptions

from documind_ai.core.exceptions import DocumentError


class PDFProcessingError(DocumentError):
    """Base exception for pdf processing failures."""


class InvalidPDFError(PDFProcessingError):
    """Raised when a pdf is invalid or cannot be opened."""


class EncryptedPDFError(PDFProcessingError):
    """Raised when a pdf requires a password."""


class NoExtractableTextError(PDFProcessingError):
    """Raised when a PDF contains no extractable text."""


class DocumentNotFoundError(DocumentError):
    """Raised when a processed document cannot be found."""


class ProcessedDocumentError(DocumentError):
    """Raised when a processed document's data is missing or invalid."""
