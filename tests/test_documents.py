import pytest
from fastapi.testclient import TestClient

from app.api.dependencies import get_vector_store
from app.main import create_app
from app.services.embeddings import get_embedding_service
from app.services.vector_store import VectorStore


class FakeEmbedder:
    def embed_documents(self, texts):
        return [[float(len(t)), 1.0] for t in texts]


@pytest.fixture
def client(tmp_path):
    app = create_app()
    store = VectorStore(str(tmp_path), "test_docs")
    app.dependency_overrides[get_vector_store] = lambda: store
    app.dependency_overrides[get_embedding_service] = FakeEmbedder
    return TestClient(app)


def upload(client, name="a.txt", content=b"Hello world"):
    return client.post("/documents/upload", files={"file": (name, content)})


def test_upload_and_list(client):
    assert upload(client).status_code == 201
    body = client.get("/documents").json()
    assert body["total"] == 1
    assert body["documents"][0]["filename"] == "a.txt"


def test_duplicate_is_rejected(client):
    upload(client)
    assert upload(client, name="renamed.txt").status_code == 409


def test_delete_removes_only_that_document(client):
    doc_id = upload(client).json()["document_id"]
    upload(client, "b.txt", b"Something else")
    assert client.delete(f"/documents/{doc_id}").status_code == 200
    assert client.get("/documents").json()["total"] == 1
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_unsupported_type(client):
    assert upload(client, name="a.exe").status_code == 415


def test_data_persists(tmp_path):
    VectorStore(str(tmp_path), "test_docs").add(
        "abc", ["text"], [[1.0, 0.0]], [{"document_id": "abc"}]
    )
    assert VectorStore(str(tmp_path), "test_docs").exists("abc")