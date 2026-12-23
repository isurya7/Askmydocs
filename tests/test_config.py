import pytest
from pydantic import ValidationError

from app.core.config import Settings


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Stop your real environment from affecting the tests."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


def make(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


def test_defaults():
    s = make()
    assert (s.chunk_size, s.chunk_overlap, s.top_k) == (800, 150, 4)
    assert s.max_file_size_bytes == 10 * 1024 * 1024


def test_env_overrides_default(monkeypatch):
    monkeypatch.setenv("TOP_K", "7")
    assert make().top_k == 7


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValidationError):
        make(chunk_size=200, chunk_overlap=200)


def test_api_key_is_masked():
    s = make(gemini_api_key="super-secret")
    assert "super-secret" not in repr(s)
