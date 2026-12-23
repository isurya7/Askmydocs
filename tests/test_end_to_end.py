import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_llm_client, get_vector_store
from app.core.config import Settings, get_settings
from app.core.errors import LLMUnavailable
from app.main import create_app
from app.services.embeddings import get_embedding_service
from app.services.llm import LLMAnswer
from app.services.vector_store import VectorStore


class FakeEmbedder:
    def embed_documents(self, texts):
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text):
        return [1.0, 0.0]


class FakeLLM:
    def generate(self, question, texts):
        return LLMAnswer(answer_found=True, answer="Priya Sen", source_numbers=[1])


class BrokenLLM:
    def generate(self, question, texts):
        raise LLMUnavailable("The language model request failed.")


@pytest.fixture
def app(tmp_path):
    app = create_app()
    store = VectorStore(str(tmp_path), "e2e")
    settings = Settings(_env_file=None, max_file_size_mb=1)
    app.dependency_overrides = {
        get_vector_store: lambda: store,
        get_embedding_service: FakeEmbedder,
        get_llm_client: FakeLLM,
        get_settings: lambda: settings,
    }
    return app


@pytest.fixture
def client(app):
    return TestClient(app)


def upload(client, name, content):
    return client.post("/documents/upload", files={"file": (name, content)})


def ask(client, question="Who is the lead?"):
    return client.post("/chat/ask", json={"question": question})


def make_pdf(text: str) -> bytes:
    """Build a tiny one-page PDF containing the given text."""
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] "
        "/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
    ]
    pdf = "%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n{body}\nendobj\n"
    xref = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    pdf += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    pdf += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
    pdf += f"startxref\n{xref}\n%%EOF"
    return pdf.encode("ascii")


def test_upload_ask_delete(client):
    doc_id = upload(client, "a.txt", b"Priya Sen leads Falcon.").json()["document_id"]
    body = ask(client).json()
    assert body["answer_found"] is True
    assert body["sources"][0]["document_id"] == doc_id

    client.delete(f"/documents/{doc_id}")
    assert ask(client).json()["answer_found"] is False


def test_pdf_upload(client):
    response = upload(client, "a.pdf", make_pdf("Priya Sen leads Falcon."))
    assert response.status_code == 201
    assert "Priya Sen" in ask(client).json()["sources"][0]["excerpt"]


def test_file_too_large(client):
    response = upload(client, "big.txt", b"x" * (1024 * 1024 + 1))
    assert response.status_code == 413


@pytest.mark.parametrize(
    "body",
    [{}, {"question": "   "}, {"question": "Valid question?", "top_k": 0}],
)
def test_invalid_question(client, body):
    assert client.post("/chat/ask", json=body).status_code == 422


def test_llm_failure_returns_503(app, client):
    upload(client, "a.txt", b"Some text")
    app.dependency_overrides[get_llm_client] = BrokenLLM
    response = ask(client)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "llm_unavailable"