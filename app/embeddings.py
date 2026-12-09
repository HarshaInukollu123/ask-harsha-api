"""Semantic search: embed chunks once, then rank them by similarity to a question.

An embedding is a vector of numbers that captures meaning. Two texts with similar
meaning get vectors that point in similar directions, which we measure with cosine
similarity. Vectors are cached on disk by a hash of their text, so unchanged chunks
are never embedded (or paid for) twice.
"""

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np

from app.config import Settings, get_settings
from app.knowledge import Chunk


class Embedder(Protocol):
    """Anything that turns a list of texts into a 2-D array of vectors."""

    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class OpenAIEmbedder:
    """Embeds text with the OpenAI embeddings API, in batches."""

    def __init__(self, settings: Settings | None = None, batch_size: int = 100):
        from openai import OpenAI  # imported here so tests don't need the library

        settings = settings or get_settings()
        self._client = OpenAI(api_key=settings.require_openai_key())
        self.name = settings.openai_embedding_model
        self._batch_size = batch_size

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            response = self._client.embeddings.create(model=self.name, input=batch)
            vectors.extend(item.embedding for item in response.data)
        return np.array(vectors, dtype=np.float32)


def _text_hash(model: str, text: str) -> str:
    return hashlib.sha256(f"{model}\n{text}".encode()).hexdigest()


def _normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to length 1, so a dot product equals cosine similarity."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


class SemanticIndex:
    """Embeds chunks (using a disk cache) and finds the ones closest to a query."""

    def __init__(self, chunks: list[Chunk], embedder: Embedder, cache_dir: Path | None = None):
        self.chunks = chunks
        self._embedder = embedder
        self._cache_path = (
            (cache_dir / f"embeddings-{embedder.name}.npz") if cache_dir else None
        )
        self._matrix = self._build()

    def _load_cache(self) -> dict[str, np.ndarray]:
        if self._cache_path is None or not self._cache_path.exists():
            return {}
        data = np.load(self._cache_path, allow_pickle=False)
        return dict(zip(data["hashes"].tolist(), data["vectors"], strict=True))

    def _save_cache(self, cache: dict[str, np.ndarray]) -> None:
        if self._cache_path is None:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self._cache_path,
            hashes=np.array(list(cache.keys())),
            vectors=np.array(list(cache.values()), dtype=np.float32),
        )

    def _build(self) -> np.ndarray:
        cache = self._load_cache()
        hashes = [_text_hash(self._embedder.name, c.embed_text) for c in self.chunks]
        missing = [i for i, h in enumerate(hashes) if h not in cache]
        if missing:
            vectors = self._embedder.embed([self.chunks[i].embed_text for i in missing])
            for i, vec in zip(missing, vectors, strict=True):
                cache[hashes[i]] = vec
            self._save_cache(cache)
        return _normalize(np.array([cache[h] for h in hashes], dtype=np.float32))

    def search(self, query: str, k: int = 5) -> list[tuple[Chunk, float]]:
        """Return the k chunks most similar in meaning to the query, best first."""
        query_vec = _normalize(self._embedder.embed([query]))[0]
        scores = self._matrix @ query_vec
        top = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in top]
