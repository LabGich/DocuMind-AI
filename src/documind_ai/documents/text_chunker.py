import re

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    text: str
    char_start: int
    char_end: int

def clean_text(text: str) -> str:
    """Normalize extracted PDF text without removing useful punctuation."""

    text = text.replace("\x00", "")
    text = text.replace("\u00a0", " ")

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r, \n")

     # Collapse excessive whitespace within lines.
    lines = [
        re.sub(r"[ \t]+", " ", line).strip()
        for line in text.split("\n")
    ]

    # Remove excessive blank lines.
    cleaned = "\n".join(
        line for line in lines if line
    )

    return cleaned.strip()

def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[TextChunk]:
    """
    Divide text into overlapping chunks.

    Chunk boundaries prefer whitespace to avoid splitting words.

    Character offsets refer to the cleaned input text.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size."
        )

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0
    chunk_index = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            minimum_boundary = start + int(chunk_size * 0.7)

            # Prefer a line break or space near the end of the chunk.
            newline_boundary = text.rfind(
                "\n", minimum_boundary, end
            )
            space_boundary = text.rfind(
                " ", minimum_boundary, end
            )

            boundary = max(newline_boundary, space_boundary)

            if boundary > start:
                end = boundary

        raw_chunk = text[start:end]

        leading_whitespace = len(raw_chunk) - len(raw_chunk.lstrip())
        trailing_whitespace = len(raw_chunk.rstrip())

        actual_start = start + leading_whitespace
        actual_end = start + trailing_whitespace

        chunk_content = text[actual_start:actual_end]

        if chunk_content:
            chunks.append(
                TextChunk(
                    chunk_index=chunk_index,
                    text=chunk_content,
                    char_start=actual_start,
                    char_end=actual_end,
                )
            )
            chunk_index += 1

        if end >= len(text):
            break

        # Move forward while retaining the requested overlap.
        next_start = max(end - overlap, start + 1)
        start = next_start

    return chunks
