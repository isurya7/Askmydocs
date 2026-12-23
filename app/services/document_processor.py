"""Save an upload safely, extract its text and split it into chunks."""
import hashlib
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.core.errors import (
    EmptyDocument,
    FileTooLarge,
    InvalidDocument,
    UnsupportedFileType,
)

ALLOWED_EXTENSIONS = {".pdf", ".txt"}
READ_BLOCK = 1024 * 1024  # 1 MB


@dataclass
class Chunk:
    text: str
    index: int
    page: int | None  # None for TXT files


def get_extension(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise UnsupportedFileType("Only PDF and TXT files are supported.")
    return ext


def save_upload(stream: BinaryIO, ext: str, max_bytes: int) -> tuple[Path, str]:
    """Copy to a temp file in blocks. Returns (path, SHA-256 of the content).

    The caller must delete the file when finished.
    """
    digest = hashlib.sha256()
    size = 0
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        path = Path(tmp.name)
        try:
            while block := stream.read(READ_BLOCK):
                size += len(block)
                if size > max_bytes:
                    raise FileTooLarge("File exceeds the size limit.")
                digest.update(block)
                tmp.write(block)
        except Exception:
            path.unlink(missing_ok=True)
            raise
    return path, digest.hexdigest()


def extract_pages(path: Path, ext: str) -> list[tuple[int | None, str]]:
    """Return (page_number, text) pairs."""
    if ext == ".pdf":
        try:
            reader = PdfReader(path)
            pages = [
                (number, page.extract_text() or "")
                for number, page in enumerate(reader.pages, start=1)
            ]
        except Exception as exc:  # pypdf can raise many error types
            raise InvalidDocument("Could not read this PDF.") from exc
    else:
        try:
            pages = [(None, path.read_text(encoding="utf-8-sig"))]
        except UnicodeDecodeError as exc:
            raise InvalidDocument("TXT files must be UTF-8 encoded.") from exc

    if not any(text.strip() for _, text in pages):
        raise EmptyDocument("No text found. Scanned PDFs are not supported.")
    return pages


def chunk_pages(
    pages: list[tuple[int | None, str]], chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks: list[Chunk] = []
    for page, text in pages:
        for piece in splitter.split_text(text):
            chunks.append(Chunk(text=piece, index=len(chunks), page=page))
    return chunks