"""Embeddings via an OpenAI-compatible /embeddings endpoint (OpenRouter by default)."""
import logging
import threading

from src.config import (
    is_allowed_model, AUTO_REPLACE_RETIRED_MODELS, EMBEDDING_API_KEY, EMBEDDING_BATCH_SIZE, EMBEDDING_MODEL,
    EMBEDDING_TIMEOUT, EMBEDDING_URL, LLM_PROVIDER, OPENROUTER_APP_NAME, OPENROUTER_APP_URL,
)
from src.llm.llm import LLMError, LLMHTTPError, limiter_for, post_json
from src.llm.replacements import embedding_candidates, is_retired

logger = logging.getLogger(__name__)


class EmbeddingError(LLMError):
    pass


# Called as listener(old_model, new_model) after a retired embedding model was replaced (the index must be rebuilt).
_model_change_listeners: list = []


def on_model_change(listener) -> None:
    if listener not in _model_change_listeners:
        _model_change_listeners.append(listener)


def _saved_override(configured: str) -> str | None:
    """The replacement picked earlier for this configured model, if it was retired."""
    try:
        from src.db import connection, init_schema
        init_schema()
        with connection() as conn:
            row = conn.execute("SELECT model FROM model_overrides WHERE purpose = 'embedding' AND configured = %s",
                               (configured,)).fetchone()
        if row and not row["model"].endswith(":free"):
            logger.warning("Ignoring saved embedding replacement %s: automatic picks must be free models", row["model"])
            return None
        return row["model"] if row else None
    except Exception as e:  # database not ready: use the configured model for now
        logger.debug("Could not read the embedding model override: %s", e)
        return None


def _save_override(configured: str, model: str, reason: str) -> None:
    from src.db import connection, init_schema
    init_schema()
    with connection() as conn:
        conn.execute(
            "INSERT INTO model_overrides (purpose, configured, model, reason, reindex_pending) "
            "VALUES ('embedding', %s, %s, %s, true) ON CONFLICT (purpose) DO UPDATE SET configured = EXCLUDED.configured, "
            "model = EXCLUDED.model, reason = EXCLUDED.reason, reindex_pending = true, updated_at = now()",
            (configured, model, reason[:500]))


class RemoteEmbeddings:
    def __init__(self, model: str = EMBEDDING_MODEL, base_url: str = EMBEDDING_URL,
                 api_key: str = EMBEDDING_API_KEY, batch_size: int = EMBEDDING_BATCH_SIZE,
                 auto_replace: bool = AUTO_REPLACE_RETIRED_MODELS):
        if not model:
            raise EmbeddingError("EMBEDDING_MODEL is not configured.")
        if not is_allowed_model(model):
            raise EmbeddingError(f"'{model}' is not a free model and LLM_FREE_ONLY is on.")
        self.configured = model
        self.base_url = base_url.rstrip("/")
        self.auto_replace = auto_replace
        self.model = (_saved_override(model) if auto_replace else None) or model
        if self.model != model:
            logger.info("Embedding model %s was retired; using %s (picked automatically)", model, self.model)
        self.url = f"{self.base_url}/embeddings"
        self.api_key = api_key
        self.batch_size = max(1, batch_size)
        self.retired: set[str] = set()
        self._replace_lock = threading.Lock()

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if LLM_PROVIDER == "openrouter" or "openrouter.ai" in self.url:
            headers["X-Title"] = OPENROUTER_APP_NAME
            if OPENROUTER_APP_URL:
                headers["HTTP-Referer"] = OPENROUTER_APP_URL
        return headers

    def _request(self, model: str, texts: list[str]) -> dict:
        return post_json(self.url, {"model": model, "input": texts, "encoding_format": "float"},
                         self._headers(), timeout=EMBEDDING_TIMEOUT, limiter=limiter_for(self.url))

    def _replace_retired(self, model: str, err: LLMHTTPError) -> None:
        """``model`` was retired: switch to the best working replacement and tell the listeners (re-index)."""
        with self._replace_lock:
            if self.model != model:
                return  # another thread already replaced it
            self.retired.add(model)
            logger.warning("Embedding model %s is retired (%s); looking for a replacement", model, err.message[:200])
            for candidate in embedding_candidates(model, self.base_url, self.retired):
                if not candidate.endswith(":free"):
                    continue  # never switch to a paid model automatically
                try:
                    data = self._request(candidate, ["replacement probe"])
                    vec = (data.get("data") or [{}])[0].get("embedding")
                    if not isinstance(vec, list) or not vec:
                        raise EmbeddingError("empty vector")
                except Exception as e:
                    logger.info("Replacement candidate %s does not work: %s", candidate, str(e)[:150])
                    if isinstance(e, LLMHTTPError) and is_retired(e):
                        self.retired.add(candidate)
                    continue
                _save_override(self.configured, candidate, f"{model} retired: {err.message}")
                self.model = candidate
                logger.warning("Embedding model switched automatically: %s → %s (%d dims). The Library is "
                               "re-indexed with it.", model, candidate, len(vec))
                break
            else:
                raise EmbeddingError(f"Embedding model {model} is retired and no working replacement was found. "
                                     "Set EMBEDDING_MODEL in .env.") from err
        for listener in list(_model_change_listeners):
            try:
                listener(model, self.model)
            except Exception:
                logger.exception("Embedding model change listener failed")

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        model = self.model
        try:
            data = self._request(model, texts)
        except LLMHTTPError as e:
            if not (self.auto_replace and is_retired(e)):
                raise
            self._replace_retired(model, e)
            data = self._request(self.model, texts)
        items = data.get("data")
        if not isinstance(items, list) or len(items) != len(texts):
            raise EmbeddingError(f"Embedding endpoint returned {len(items or [])} vectors for {len(texts)} inputs")
        items = sorted(items, key=lambda d: d.get("index", 0))
        vectors = [d.get("embedding") for d in items]
        if not all(isinstance(v, list) and v for v in vectors):
            raise EmbeddingError("Embedding endpoint returned an empty or non-float vector")
        dims = {len(v) for v in vectors}
        if len(dims) != 1:
            raise EmbeddingError("Embedding endpoint returned vectors of different sizes")
        return vectors

    def embed_documents(self, texts: list[str], progress=None) -> list[list[float]]:
        while True:
            model = self.model
            out: list[list[float]] = []
            for i in range(0, len(texts), self.batch_size):
                out.extend(self._embed_batch(texts[i:i + self.batch_size]))
                if self.model != model:
                    break  # replaced mid-way: vectors from two models don't mix, start over with the new one
                if progress:
                    progress(min(len(texts), i + self.batch_size), len(texts))
            else:
                return out

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]


_embeddings: RemoteEmbeddings | None = None
_lock = threading.Lock()


def get_embeddings() -> RemoteEmbeddings:
    global _embeddings
    with _lock:
        if _embeddings is None:
            _embeddings = RemoteEmbeddings()
        return _embeddings


def active_embedding_model() -> str:
    """The model actually in use (the configured one, or its automatic replacement)."""
    return getattr(get_embeddings(), "model", None) or EMBEDDING_MODEL


def set_embeddings(embeddings) -> None:
    """Override the embeddings client (used by tests)."""
    global _embeddings
    with _lock:
        _embeddings = embeddings
