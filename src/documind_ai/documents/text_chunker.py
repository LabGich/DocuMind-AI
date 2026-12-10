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
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

    cleaned = "\n".join(line for line in lines if line)

    return cleaned.strip()


def _find_boundary(
    text: str,
    start: int,
    limit: int,
    minimum: int,
) -> int:
    """Find the best natural chunk-ending boundary."""

    # 1. Prefer paragraph boundaries within the target window.
    paragraph_matches = list(re.finditer(r"\n\s*\n", text[start:limit]))

    valid_paragraphs = [
        start + match.end()
        for match in paragraph_matches
        if start + match.end() >= minimum
    ]

    if valid_paragraphs:
        return valid_paragraphs[-1]

    # 2. Prefer sentence boundaries within the target window.
    sentence_pattern = r"""(?<=[.!?])["')\]]*\s+"""

    sentence_matches = list(re.finditer(sentence_pattern, text[start:limit]))

    valid_sentences = [
        start + match.end()
        for match in sentence_matches
        if start + match.end() >= minimum
    ]

    if valid_sentences:
        return valid_sentences[-1]

    # 3. If no sentence boundary exists, look beyond the target
    # window before accepting a weaker boundary.
    sentence_match = re.search(
        sentence_pattern,
        text[limit:],
    )

    if sentence_match:
        return limit + sentence_match.end()

    # 4. Fall back to a line boundary.
    line_matches = list(re.finditer(r"\n", text[start:limit]))

    valid_lines = [
        start + match.end() for match in line_matches if start + match.end() >= minimum
    ]

    if valid_lines:
        return valid_lines[-1]

    # 5. Finally, use a word boundary.
    whitespace_matches = list(re.finditer(r"\s+", text[start:limit]))

    valid_whitespace = [
        start + match.end()
        for match in whitespace_matches
        if start + match.end() >= minimum
    ]

    if valid_whitespace:
        return valid_whitespace[-1]

    # 6. If necessary, extend to the next word boundary.
    whitespace_match = re.search(r"\s+", text[limit:])

    if whitespace_match:
        return limit + whitespace_match.end()

    return len(text)


def _find_next_start(
    text: str,
    end: int,
    overlap: int,
) -> int:
    """Find a natural starting boundary while retaining overlap."""

    proposed = max(0, end - overlap)

    if proposed == 0:
        return 0

    # Prefer starting at the beginning of a sentence.
    sentence_pattern = r"""(?<=[.!?])["')\]]*\s+"""

    sentence_matches = list(re.finditer(sentence_pattern, text[proposed:end]))

    if sentence_matches:
        return proposed + sentence_matches[-1].end()

    # If the text contains sentence punctuation but there is no
    # sentence boundary in the overlap region, start at the
    # previous chunk's end rather than splitting a sentence.
    if re.search(r"[.!?]", text):
        return end

    # For text without sentence punctuation (e.g. bullet lists),
    # retain overlap at a word boundary.
    whitespace_match = re.search(r"\s+", text[proposed:end])

    if whitespace_match:
        return proposed + whitespace_match.end()

    return end


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[TextChunk]:
    """Create overlapping chunks using natural text boundaries."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1.")

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0
    chunk_index = 0

    while start < len(text):
        hard_limit = min(start + chunk_size, len(text))

        if hard_limit == len(text):
            end = hard_limit
        else:
            minimum_boundary = start + int(chunk_size * 0.7)

            end = _find_boundary(
                text=text,
                start=start,
                limit=hard_limit,
                minimum=minimum_boundary,
            )

        chunk_content = text[start:end].strip()

        if chunk_content:
            # Account for whitespace removed by strip().
            leading = len(text[start:end]) - len(text[start:end].lstrip())
            trailing = len(text[start:end].rstrip())

            actual_start = start + leading
            actual_end = start + trailing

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

        next_start = _find_next_start(
            text=text,
            end=end,
            overlap=overlap,
        )

        if next_start <= start:
            next_start = end

        start = next_start

    return chunks
