"""Text extraction for PDF, TXT and Markdown knowledge documents."""
import io
from pathlib import PurePath

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from app.core.exceptions import DocumentProcessingError, UnsupportedDocumentError

SUPPORTED_EXTENSIONS = {".pdf": "application/pdf", ".txt": "text/plain", ".md": "text/markdown"}


def detect_extension(filename: str) -> str:
    extension = PurePath(filename or "").suffix.lower()
    if extension == ".markdown":
        extension = ".md"
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError(
            f"Unsupported document type '{extension or 'unknown'}'. Supported: PDF, TXT, Markdown."
        )
    return extension


def _parse_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise DocumentProcessingError("Encrypted PDF files are not supported")
        pages = [page.extract_text() or "" for page in reader.pages]
    except DocumentProcessingError:
        raise
    except (PyPdfError, ValueError, KeyError, OSError) as exc:
        raise DocumentProcessingError(f"Could not read PDF: {type(exc).__name__}") from exc
    return "\n\n".join(page.strip() for page in pages if page.strip())


def _parse_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            return data.decode(encoding)
        except UnicodeError:
            continue
    raise DocumentProcessingError("Text document is not valid UTF-8 or UTF-16")


def extract_text(filename: str, data: bytes) -> str:
    """Return the plain text of a document, or raise a DocumentProcessingError."""
    extension = detect_extension(filename)
    if not data:
        raise DocumentProcessingError("The uploaded document is empty")
    text = _parse_pdf(data) if extension == ".pdf" else _parse_text(data)
    text = text.replace("\x00", "").strip()
    if not text:
        raise DocumentProcessingError("No extractable text was found in the document")
    return text
