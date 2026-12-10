from dataclasses import dataclass

import pymupdf

from .exceptions import EncryptedPDFError, InvalidPDFError, NoExtractableTextError


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int
    text: str


def extract_pages(pdf_bytes: bytes) -> list[ExtractedPage]:
    """Extract text from a pdf, preserving its original page numbers
    Args: pdf_bytes: the pdf file contents as bytes
    Returns: a list of pages containing extracted text
    Raises:
        InvalidPDFError: if file isnt a readable pdf
        EncryptedPDFError: if the pdf requires a password
        NoExtractableText: if no page contains extractable text
    """

    if not pdf_bytes:
        raise InvalidPDFError("The uploaded PDF is empty.")

    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            if document.needs_pass:
                raise EncryptedPDFError(
                    "Password encrypted PDF's are not currently supported"
                )

            extracted_pages = []

            for page_index, page in enumerate(document):
                text = page.get_text("text")

                extracted_pages.append(
                    ExtractedPage(page_number=page_index + 1, text=text)
                )

    except EncryptedPDFError:
        raise
    except Exception as exc:
        raise InvalidPDFError(
            "The uploaded file could not be read as a valid PDF"
        ) from exc

    if not any(page.text.strip() for page in extracted_pages):
        raise NoExtractableTextError(
            "No extractable text was found. The PDF may contain scanned images."
        )

    return extracted_pages
