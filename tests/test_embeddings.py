import numpy as np

from app.services.embeddings import EmbeddingService


class FakeModel:
    def encode(self, texts, **kwargs):
        return np.array([[float(len(t)), 1.0] for t in texts])


def make_service(calls: list) -> EmbeddingService:
    def loader(name):
        calls.append(name)
        return FakeModel()

    return EmbeddingService("fake", loader=loader)


def test_model_is_not_loaded_at_startup():
    calls = []
    make_service(calls)
    assert calls == []


def test_model_loads_once():
    calls = []
    service = make_service(calls)
    service.embed_query("a")
    service.embed_query("b")
    assert calls == ["fake"]


def test_embed_documents_keeps_order():
    service = make_service([])
    assert service.embed_documents(["a", "abc"]) == [[1.0, 1.0], [3.0, 1.0]]


def test_empty_list():
    calls = []
    assert make_service(calls).embed_documents([]) == []
    assert calls == []