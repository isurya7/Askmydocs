import logging
from functools import lru_cache
from threading import Lock

from app.core.config import get_settings

logger = logging.getLogger(__name__)


def load_model(name: str):
    # Imported here because it is slow and pulls in PyTorch.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


class EmbeddingService:
    def __init__(self, model_name: str, loader=load_model):
        self.model_name = model_name
        self._loader = loader
        self._model = None
        self._lock = Lock()

    @property
    def model(self):
        """Load on first use, only once even with concurrent requests."""
        if self._model is None:
            with self._lock:
                if self._model is None:
                    logger.info("Loading embedding model %s", self.model_name)
                    self._model = self._loader(self.model_name)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@lru_cache
def get_embedding_service() -> EmbeddingService:
    """One shared instance; FastAPI routes receive it through Depends."""
    return EmbeddingService(get_settings().embedding_model)