import io
from collections.abc import Iterator
from pathlib import PurePath

from docx import Document as DocxDocument
from pypdf import PdfReader

from ..domain.errors import InvalidDocument, UnsupportedType
from ..domain.models import Page

CONTENT_TYPES = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}


def content_type_for(filename: str) -> str:
    """Trust the extension, not the client's Content-Type; the parser validates the bytes."""
    try:
        return CONTENT_TYPES[PurePath(filename).suffix.lower()]
    except KeyError:
        raise UnsupportedType(f"Supported types: {', '.join(CONTENT_TYPES)}") from None


def _raw_pages(data: bytes, content_type: str) -> Iterator[Page]:
    if content_type == "application/pdf":
        for number, page in enumerate(PdfReader(io.BytesIO(data)).pages, start=1):
            yield Page(page.extract_text() or "", number)
    elif content_type == CONTENT_TYPES[".docx"]:
        doc = DocxDocument(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        parts += [" | ".join(c.text for c in row.cells) for t in doc.tables for row in t.rows]
        yield Page("\n".join(parts))
    else:
        yield Page(data.decode("utf-8-sig"))


def parse(data: bytes, content_type: str, max_chars: int) -> list[Page]:
    pages, total = [], 0
    try:
        for page in _raw_pages(data, content_type):
            text = page.text.replace("\x00", "").strip()
            total += len(text)
            if total > max_chars:
                raise InvalidDocument(f"Extracted text exceeds {max_chars} characters")
            if text:
                pages.append(Page(text, page.number))
    except InvalidDocument:
        raise
    except Exception as exc:  # third-party parsers raise many unrelated types
        raise InvalidDocument(f"Could not parse file ({type(exc).__name__})") from exc
    if not pages:
        raise InvalidDocument("No extractable text (scanned documents need OCR)")
    return pages
