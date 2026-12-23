import pytest

from app.core.config import Settings
from app.core.errors import LLMUnavailable
from app.services.llm import GeminiClient, LLMAnswer
from app.services.rag import RAGService
from app.services.vector_store import VectorStore


class FakeEmbedder:
    def embed_query(self, text):
        return [1.0, 0.0]


class FakeLLM:
    def __init__(self, found=True, numbers=(1,)):
        self.result = LLMAnswer(
            answer_found=found, answer="Blue.", source_numbers=list(numbers)
        )
        self.calls = 0

    def generate(self, question, texts):
        self.calls += 1
        return self.result


def make_service(tmp_path, llm, vector=(1.0, 0.0)):
    store = VectorStore(str(tmp_path), "rag_test")
    meta = {"document_id": "d1", "filename": "a.txt"}
    store.add("d1", ["The sky is blue."], [list(vector)], [meta])
    return RAGService(store, FakeEmbedder(), llm, Settings(_env_file=None))


def test_answer_with_sources(tmp_path):
    result = make_service(tmp_path, FakeLLM()).ask("Sky colour?")
    assert result["answer_found"] is True
    assert result["sources"][0]["filename"] == "a.txt"


def test_irrelevant_chunks_skip_llm(tmp_path):
    llm = FakeLLM()
    result = make_service(tmp_path, llm, vector=(0.0, 1.0)).ask("Sky colour?")
    assert result["answer_found"] is False
    assert llm.calls == 0


def test_llm_says_not_found(tmp_path):
    result = make_service(tmp_path, FakeLLM(found=False)).ask("Sky colour?")
    assert result["sources"] == []


def test_invalid_citation_is_rejected(tmp_path):
    result = make_service(tmp_path, FakeLLM(numbers=(9,))).ask("Sky colour?")
    assert result["answer_found"] is False


def test_missing_key():
    with pytest.raises(LLMUnavailable):
        GeminiClient(None, "any").generate("q", ["text"])