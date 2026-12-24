"""Embedding providers behind LangChain's `Embeddings` interface.

* sentence-transformers: real local semantic embeddings (default).
* hash: deterministic feature-hashing embedder with no model download, for tests and
  offline demos. It matches on shared words only, so retrieval quality is much lower.

The provider is chosen explicitly through EMBEDDING_PROVIDER. There is no silent switch
between them, because vectors from different embedders must never share one table.
"""
import hashlib
import logging
import math
import re
import threading

from langchain_core.embeddings import Embeddings

from app.core.config import get_settings
from app.core.exceptions import EmbeddingError

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset(
    "a an and are as at be but by can for from has have how i if in is it its my of on or our "
    "that the their them then there this to was we were what when which who will with you your "
    "not no do does did so am me they he she been being please hi hello thanks thank".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def _stem(token: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


class HashEmbeddings(Embeddings):
    def __init__(self, dimension: int):
        self.dimension = dimension

    def _embed(self, text: str) -> list[float]:
        tokens = [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]
        features = [(t, 1.0) for t in tokens] + [(f"{a}_{b}", 0.5) for a, b in zip(tokens, tokens[1:])]
        vector = [0.0] * self.dimension
        for feature, weight in features:
            digest = int.from_bytes(hashlib.md5(feature.encode("utf-8")).digest(), "big")
            sign = 1.0 if (digest >> 64) & 1 else -1.0
            vector[digest % self.dimension] += sign * weight
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            vector[0] = 1.0
            return vector
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class SentenceTransformerEmbeddings(Embeddings):
    """Local Sentence Transformers model, loaded lazily on first use."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    logger.info("loading embedding model", extra={"embedding_model": self.model_name})
                    self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        vectors = self._load().encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False, batch_size=32
        )
        return [[float(x) for x in row] for row in vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0]


_cache: dict[tuple[str, str, int], Embeddings] = {}
_cache_lock = threading.Lock()


def get_embeddings() -> Embeddings:
    settings = get_settings()
    key = (settings.embedding_provider, settings.embedding_model, settings.embedding_dimension)
    with _cache_lock:
        if key not in _cache:
            if settings.embedding_provider == "hash":
                _cache[key] = HashEmbeddings(settings.embedding_dimension)
            else:
                _cache[key] = SentenceTransformerEmbeddings(settings.embedding_model)
        return _cache[key]


def embedding_model_label() -> str:
    settings = get_settings()
    if settings.embedding_provider == "hash":
        return f"hash-{settings.embedding_dimension}"
    return settings.embedding_model


def _check(vectors: list[list[float]], expected_count: int) -> list[list[float]]:
    dimension = get_settings().embedding_dimension
    if len(vectors) != expected_count:
        raise EmbeddingError("Embedding model returned an unexpected number of vectors")
    for vector in vectors:
        if len(vector) != dimension:
            raise EmbeddingError(
                f"Embedding dimension mismatch: model produced {len(vector)}, EMBEDDING_DIMENSION is {dimension}"
            )
        if not all(math.isfinite(x) for x in vector):
            raise EmbeddingError("Embedding model returned non-finite values")
    return vectors


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    try:
        vectors = get_embeddings().embed_documents(texts)
    except EmbeddingError:
        raise
    except Exception as exc:
        logger.error("embedding generation failed", extra={"error_type": type(exc).__name__})
        raise EmbeddingError(f"Could not generate embeddings ({type(exc).__name__})") from exc
    return _check(vectors, len(texts))


def embed_query(text: str) -> list[float]:
    try:
        vector = get_embeddings().embed_query(text)
    except EmbeddingError:
        raise
    except Exception as exc:
        logger.error("query embedding failed", extra={"error_type": type(exc).__name__})
        raise EmbeddingError(f"Could not generate embeddings ({type(exc).__name__})") from exc
    return _check([vector], 1)[0]
