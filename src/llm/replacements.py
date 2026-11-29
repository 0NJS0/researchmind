"""Pick a replacement when a configured model is retired upstream.

OpenRouter answers HTTP 410 ("reached its end of life") for retired models. The replacement is the best
available model for the same purpose, ranked by: same model family (e.g. ``nvidia/nemotron-*-embed``), same
vendor, same size (``1b``, ``120b`` …), newest version, then largest context. An automatic pick is ALWAYS a
free model (id ending in ':free' and listed at zero price), whatever LLM_FREE_ONLY says: a paid model is only
ever used when it is set explicitly in .env. Models with an announced expiration date are avoided.
"""
import logging
import math
import re
import threading
import time
from datetime import datetime, timedelta, timezone

import httpx

from src.config import LLM_API_KEY

logger = logging.getLogger(__name__)

CATALOGUE_TTL = 6 * 3600         # seconds a fetched catalogue is reused
EXPIRY_MARGIN = timedelta(days=14)  # skip models that are announced to go away this soon

_RETIRED_TEXT = ("end of life", "no longer available", "has been deprecated", "been retired", "is deprecated",
                 "not a valid model", "model not found", "does not exist")


def is_retired(err) -> bool:
    """The error says the model is gone for good (not rate limited, overloaded or temporarily without a provider)."""
    status = getattr(err, "status", None)
    message = str(getattr(err, "message", "") or err).lower()
    if status == 410:
        return True
    return status in (400, 404) and "model" in message and any(t in message for t in _RETIRED_TEXT)


# ── model id parsing ──

_SIZE_RE = re.compile(r"[-_](?:a)?(\d+(?:\.\d+)?)([bm])(?=$|[-_])")
_VERSION_RE = re.compile(r"[-_]v?(\d+(?:\.\d+)*)(?=$|[-_])")


def _base(model_id: str) -> str:
    return model_id.lower().split(":", 1)[0]


def _size(model_id: str) -> float | None:
    """Parameter count in billions (the largest size token: total, not active, parameters)."""
    sizes = [float(n) / (1000 if unit == "m" else 1) for n, unit in _SIZE_RE.findall(_base(model_id))]
    return max(sizes) if sizes else None


def _version(model_id: str) -> tuple:
    name = _SIZE_RE.sub("", _base(model_id).split("/", 1)[-1])
    m = _VERSION_RE.search(name)
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()


def family(model_id: str) -> str:
    """'nvidia/nemotron-3.5-embed-1b:free' → 'nvidia/nemotron-embed'."""
    name = _SIZE_RE.sub("", _base(model_id))
    name = _VERSION_RE.sub("", name)
    return re.sub(r"[-_]{2,}", "-", name).strip("-_")


def _vendor(model_id: str) -> str:
    return _base(model_id).split("/", 1)[0]


# ── catalogues ──

_cache: dict[str, tuple[float, list[dict]]] = {}
_cache_lock = threading.Lock()


def _fetch(url: str) -> list[dict]:
    with _cache_lock:
        hit = _cache.get(url)
        if hit and time.monotonic() - hit[0] < CATALOGUE_TTL:
            return hit[1]
    headers = {"Authorization": f"Bearer {LLM_API_KEY}"} if LLM_API_KEY else {}
    resp = httpx.get(url, headers=headers, timeout=20)
    resp.raise_for_status()
    data = resp.json().get("data") or []
    with _cache_lock:
        _cache[url] = (time.monotonic(), data)
    return data


def _expiring(entry: dict) -> bool:
    raw = entry.get("expiration_date")
    if not raw:
        return False
    try:
        when = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return False
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return when - datetime.now(timezone.utc) < EXPIRY_MARGIN


def is_free(entry: dict) -> bool:
    """Free beyond doubt: a ':free' id AND every listed price is zero (a missing price list doesn't count as free)."""
    if not str(entry.get("id") or "").endswith(":free"):
        return False
    pricing = entry.get("pricing")
    if not isinstance(pricing, dict) or not pricing:
        return False
    try:
        return all(float(v or 0) == 0 for v in pricing.values())
    except (TypeError, ValueError):
        return False


def rank(old: str, entries: list[dict], exclude: set[str]) -> list[str]:
    """Candidate ids from a catalogue, best replacement first."""
    old_family, old_vendor, old_size = family(old), _vendor(old), _size(old)
    scored = []
    for e in entries:
        mid = e.get("id") or ""
        if not mid or mid in exclude or _base(mid) == _base(old) or not is_free(e) or _expiring(e):
            continue
        size = _size(mid)
        size_gap = abs(math.log(size / old_size)) if size and old_size else 99.0
        scored.append(((family(mid) == old_family, _vendor(mid) == old_vendor, -size_gap, _version(mid),
                        e.get("context_length") or 0), mid))
    scored.sort(key=lambda t: t[0], reverse=True)
    return [mid for _, mid in scored]


def embedding_candidates(old: str, base_url: str, exclude: set[str]) -> list[str]:
    try:
        entries = _fetch(f"{base_url.rstrip('/')}/embeddings/models")
    except Exception as e:
        logger.warning("Could not load the embedding model catalogue: %s", e.__class__.__name__)
        return []
    return rank(old, entries, exclude)


def chat_candidates(old: str, base_url: str, exclude: set[str]) -> list[str]:
    try:
        entries = _fetch(f"{base_url.rstrip('/')}/models")
    except Exception as e:
        logger.warning("Could not load the chat model catalogue: %s", e.__class__.__name__)
        return []
    text_models = []
    for e in entries:
        arch = e.get("architecture") or {}
        outputs = arch.get("output_modalities") or ["text"]
        inputs = arch.get("input_modalities") or ["text"]
        if "text" in outputs and "text" in inputs and (e.get("context_length") or 0) >= 32_000 \
                and "embed" not in (e.get("id") or ""):
            text_models.append(e)
    return rank(old, text_models, exclude)
