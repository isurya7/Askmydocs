import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.errors import DocumentNotFound
from app.main import create_app
from app.schemas import AskRequest


@pytest.fixture
def client():
    app = create_app()

    # Throwaway routes that only exist to trigger errors.
    @app.get("/test/missing")
    def missing():
        raise DocumentNotFound("No such document.")

    @app.get("/test/crash")
    def crash():
        raise RuntimeError("secret detail")

    return TestClient(app, raise_server_exceptions=False)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": "0.1.0"}


def test_app_error(client):
    r = client.get("/test/missing")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "document_not_found"


def test_unknown_route_uses_same_shape(client):
    r = client.get("/nope")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "http_error"


def test_crash_hides_internals(client):
    r = client.get("/test/crash")
    assert r.status_code == 500
    assert "secret detail" not in r.text


def test_blank_question_rejected():
    with pytest.raises(ValidationError):
        AskRequest(question="     ")