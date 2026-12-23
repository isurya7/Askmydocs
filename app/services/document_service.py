"""The ingestion pipeline: save, extract, chunk, embed, store."""
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO

from app.core.config import Settings
from app.core.errors import DuplicateDocument
from app.services.document_processor import (
    chunk_pages,
    extract_pages,
    get_extension,
    save_upload,
)
from app.services.embeddings import EmbeddingService
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


class DocumentService:
    def __init__(
        self, store: VectorStore, embedder: EmbeddingService, settings: Settings
    ):
        self.store = store
        self.embedder = embedder
        self.settings = settings

    def ingest(self, filename: str, stream: BinaryIO) -> dict:
        filename = Path(filename).name
        ext = get_extension(filename)
        path, document_id = save_upload(
            stream, ext, self.settings.max_file_size_bytes
        )
        try:
            # Check early to avoid wasted embedding work.
            if self.store.exists(document_id):
                raise DuplicateDocument("This document is already indexed.")
            chunks = chunk_pages(
                extract_pages(path, ext),
                self.settings.chunk_size,
                self.settings.chunk_overlap,
            )
        finally:
            path.unlink(missing_ok=True)

        texts = [c.text for c in chunks]
        info = {
            "document_id": document_id,
            "filename": filename,
            "chunk_count": len(chunks),
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        }
        metadatas = []
        for chunk in chunks:
            meta = {**info, "chunk_index": chunk.index}
            if chunk.page is not None:  # Chroma rejects None values
                meta["page"] = chunk.page
            metadatas.append(meta)

        self.store.add(
            document_id, texts, self.embedder.embed_documents(texts), metadatas
        )
        logger.info("Indexed %s (%d chunks)", filename, len(chunks))
        return info