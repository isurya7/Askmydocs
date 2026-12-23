from functools import lru_cache

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.services.document_service import DocumentService
from app.services.embeddings import EmbeddingService, get_embedding_service
from app.services.llm import GeminiClient
from app.services.rag import RAGService
from app.services.vector_store import VectorStore


@lru_cache
def get_vector_store() -> VectorStore:
    settings = get_settings()
    return VectorStore(settings.chroma_persist_dir, settings.chroma_collection)


def get_document_service(
    store: VectorStore = Depends(get_vector_store),
    embedder: EmbeddingService = Depends(get_embedding_service),
    settings: Settings = Depends(get_settings),
) -> DocumentService:
    return DocumentService(store, embedder, settings)


@lru_cache
def get_llm_client() -> GeminiClient:
    settings = get_settings()
    key = settings.gemini_api_key
    return GeminiClient(
        key.get_secret_value() if key else None, settings.gemini_model
    )


def get_rag_service(
    store: VectorStore = Depends(get_vector_store),
    embedder: EmbeddingService = Depends(get_embedding_service),
    llm: GeminiClient = Depends(get_llm_client),
    settings: Settings = Depends(get_settings),
) -> RAGService:
    return RAGService(store, embedder, llm, settings)