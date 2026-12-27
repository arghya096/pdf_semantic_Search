"""Embedding providers: Gemini, OpenAI, Azure OpenAI and local Ollama models."""

import logging
import math
import re
import threading
import time
from collections import deque

from .config import MAX_INDEXED_DIM, Settings

log = logging.getLogger(__name__)

MAX_ATTEMPTS = 8
MAX_BACKOFF_S = 90


def _normalize(vector):
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


def _status(exc):
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    return status if isinstance(status, int) else None


def _is_retryable(exc):
    status = _status(exc)
    # No HTTP status usually means a network error, which is worth retrying.
    return status is None or status == 429 or status >= 500


def _retry_delay(exc, attempt):
    """Use the server's retry hint (e.g. Gemini RESOURCE_EXHAUSTED 'retryDelay': '37s') when present."""
    match = re.search(r"retry[^0-9]{0,20}(\d+(?:\.\d+)?)\s*s", str(exc), re.IGNORECASE)
    if match:
        return min(float(match.group(1)) + 1, MAX_BACKOFF_S)
    base = 10 if _status(exc) == 429 else 1
    return min(base * 2 ** (attempt - 1), MAX_BACKOFF_S)


def _estimate_tokens(texts):
    return sum(len(t) for t in texts) // 4 + len(texts)


class RateLimiter:
    """Sliding one-minute window on requests and estimated tokens; 0 disables a limit."""

    def __init__(self, max_rpm, max_tpm):
        self.max_rpm = max_rpm
        self.max_tpm = max_tpm
        self._events = deque()
        self._lock = threading.Lock()

    def acquire(self, tokens):
        if not self.max_rpm and not self.max_tpm:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                while self._events and now - self._events[0][0] >= 60:
                    self._events.popleft()
                used = sum(t for _, t in self._events)
                rpm_ok = not self.max_rpm or len(self._events) < self.max_rpm
                tpm_ok = not self.max_tpm or not self._events or used + tokens <= self.max_tpm
                if rpm_ok and tpm_ok:
                    self._events.append((now, tokens))
                    return
                wait = 60 - (now - self._events[0][0]) + 0.1
            log.info("Embedding rate limit reached; waiting %.1fs", wait)
            time.sleep(wait)


class Embedder:
    def __init__(self, settings: Settings):
        self.provider = settings.embedding_provider
        self.model = settings.embedding_model
        self.dim = settings.embedding_dim
        self.batch_size = settings.embedding_batch_size
        self.query_prefix = settings.embedding_query_prefix
        self.document_prefix = settings.embedding_document_prefix
        self._limiter = RateLimiter(settings.embedding_max_rpm, settings.embedding_max_tpm)
        self._client = self._create_client(settings)
        if self.dim == 0:
            self.dim = self._detect_dim()

    def _detect_dim(self):
        try:
            dim = len(self._embed_batch(["dimension probe"], is_query=True)[0])
        except Exception as exc:
            raise RuntimeError(
                f"Cannot reach embedding model '{self.model}' via Ollama ({exc}). "
                f"Is Ollama running, and was the model pulled (ollama pull {self.model})?"
            ) from exc
        if dim > MAX_INDEXED_DIM:
            raise ValueError(f"{self.model} produces {dim} dimensions; HNSW supports at most {MAX_INDEXED_DIM}")
        log.info("Embedding model %s produces %d dimensions", self.model, dim)
        return dim

    @property
    def model_id(self):
        """Stored with every document so vectors from different models are never compared."""
        return f"{self.provider}:{self.model}:{self.dim}"

    def _create_client(self, settings):
        if self.provider == "gemini":
            from google import genai

            return genai.Client()  # reads GEMINI_API_KEY or GOOGLE_API_KEY
        if self.provider == "openai":
            from openai import OpenAI

            return OpenAI()  # reads OPENAI_API_KEY
        if self.provider == "ollama":
            from ollama import Client

            return Client(host=settings.ollama_base_url)
        from openai import AzureOpenAI

        return AzureOpenAI(  # reads AZURE_OPENAI_API_KEY
            azure_endpoint=settings.azure_openai_endpoint,
            api_version=settings.azure_openai_api_version,
        )

    def _embed_batch(self, texts, is_query):
        if self.provider == "gemini":
            from google.genai import types

            result = self._client.models.embed_content(
                model=self.model,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT",
                    output_dimensionality=self.dim,
                ),
            )
            return [e.values for e in result.embeddings]

        if self.provider == "ollama":
            prefix = self.query_prefix if is_query else self.document_prefix
            response = self._client.embed(model=self.model, input=[prefix + t for t in texts])
            return response["embeddings"]

        kwargs = {"model": self.model, "input": texts}
        # Only text-embedding-3* accepts a custom size; Azure deployment names may hide the model.
        if "text-embedding-3" in self.model or (self.provider == "azure_openai" and self.dim != 1536):
            kwargs["dimensions"] = self.dim
        response = self._client.embeddings.create(**kwargs)
        return [d.embedding for d in sorted(response.data, key=lambda d: d.index)]

    def _embed_with_retry(self, texts, is_query):
        tokens = _estimate_tokens(texts)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._limiter.acquire(tokens)
            try:
                return self._embed_batch(texts, is_query)
            except Exception as exc:
                if attempt == MAX_ATTEMPTS or not _is_retryable(exc):
                    raise
                wait = _retry_delay(exc, attempt)
                log.warning("Embedding request failed (%s); retry %d/%d in %.0fs",
                            str(exc)[:200], attempt, MAX_ATTEMPTS - 1, wait)
                time.sleep(wait)

    def _embed(self, texts, is_query):
        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            for vector in self._embed_with_retry(batch, is_query):
                if len(vector) != self.dim:
                    raise ValueError(f"Model returned {len(vector)} dimensions, expected {self.dim}")
                # Reduced-dimension Gemini/OpenAI vectors are not unit length; cosine needs it.
                vectors.append(_normalize(vector))
        return vectors

    def embed_documents(self, texts):
        return self._embed(list(texts), is_query=False)

    def embed_query(self, text):
        return self._embed([text], is_query=True)[0]
