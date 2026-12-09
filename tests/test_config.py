"""testing"""
import pytest

from app.config import Settings, get_settings


def test_defaults_load():
    s = get_settings()
    assert s.openai_chat_model
    assert s.openai_embedding_model


def test_knowledge_files_exist():
    files = sorted(get_settings().knowledge_dir.glob("*.md"))
    assert len(files) >= 7


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = Settings(_env_file=None)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        s.require_openai_key()
