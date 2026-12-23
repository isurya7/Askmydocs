"""All ChromaDB operations live here."""
from threading import Lock

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.core.errors import DocumentNotFound, DuplicateDocument


class VectorStore:
    def __init__(self, path: str, collection_name: str):
        self.client = chromadb.PersistentClient(
            path=path, settings=ChromaSettings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,  # we supply our own vectors
        )
        self._lock = Lock()

    def search(self, embedding: list[float], top_k: int) -> list[dict]:
        result = self.collection.query(
            query_embeddings=[embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        return [
            {**meta, "text": text, "score": 1 - distance}  # cosine similarity
            for text, meta, distance in zip(
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]

    def _chunk_ids(self, document_id: str) -> list[str]:
        result = self.collection.get(where={"document_id": document_id}, include=[])
        return result["ids"]

    def exists(self, document_id: str) -> bool:
        return bool(self._chunk_ids(document_id))

    def add(self, document_id, texts, embeddings, metadatas) -> None:
        ids = [f"{document_id}:{i}" for i in range(len(texts))]
        size = self.client.get_max_batch_size()
        with self._lock:  # stops two identical uploads racing each other
            if self.exists(document_id):
                raise DuplicateDocument("This document is already indexed.")
            try:
                for start in range(0, len(ids), size):
                    end = start + size
                    self.collection.add(
                        ids=ids[start:end],
                        documents=texts[start:end],
                        embeddings=embeddings[start:end],
                        metadatas=metadatas[start:end],
                    )
            except Exception:
                # Never leave a half-indexed document behind.
                self.collection.delete(where={"document_id": document_id})
                raise

    def list_documents(self) -> list[dict]:
        result = self.collection.get(include=["metadatas"])
        documents = {}
        for meta in result["metadatas"]:
            documents[meta["document_id"]] = {
                key: meta[key]
                for key in ("document_id", "filename", "chunk_count", "uploaded_at")
            }
        return sorted(documents.values(), key=lambda d: d["uploaded_at"])

    def delete(self, document_id: str) -> int:
        with self._lock:
            count = len(self._chunk_ids(document_id))
            if count == 0:
                raise DocumentNotFound("No document with that ID.")
            self.collection.delete(where={"document_id": document_id})
        return count