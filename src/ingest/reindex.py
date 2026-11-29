"""Rebuild the Library index after a retired embedding model was replaced automatically.

Vectors from two embedding models can't be compared, so the old index is cleared and every paper folder under
PAPERS_DIR is indexed again, one paper at a time: an interruption (rate limit, restart) keeps the papers done so
far, and the next run only does the rest. ``model_overrides.reindex_pending`` stays set until it finishes, so a
restart resumes it. The job shows up in the Library's job list like a manual re-index.
"""
import logging
import threading
import time
from pathlib import Path

from src.config import PAPERS_DIR
from src.db import connection, init_schema
from src.ingest.chunker import chunk_documents
from src.ingest.embeddings import active_embedding_model, on_model_change
from src.ingest.loader import load_paper
from src.llm.llm import LLMError, QuotaExhausted
from src.reports import report_jobs

logger = logging.getLogger(__name__)

RETRY_LATER_SECONDS = 30 * 60   # after a failed run (quota, outage), try again this much later
PAPER_RETRIES = 3               # tries per paper before the run gives up for now
JOB_WAIT_SECONDS = 30           # wait for another Library job (report, manual re-index) to finish

_lock = threading.Lock()
_running = False
_status = ""


def reindex_status() -> str:
    """Short progress text while an automatic re-index runs, else ''."""
    return _status


def _pending() -> bool:
    init_schema()
    with connection() as conn:
        row = conn.execute("SELECT reindex_pending FROM model_overrides WHERE purpose = 'embedding'").fetchone()
    return bool(row and row["reindex_pending"])


def _clear_pending() -> None:
    with connection() as conn:
        conn.execute("UPDATE model_overrides SET reindex_pending = false, updated_at = now() "
                     "WHERE purpose = 'embedding'")


def _indexed() -> set[tuple[str, str]]:
    with connection() as conn:
        return {(r["topic"], r["paper_id"]) for r in conn.execute("SELECT DISTINCT topic, paper_id FROM chunks")}


def _paper_dirs() -> list[tuple[str, Path]]:
    root = Path(PAPERS_DIR)
    if not root.is_dir():
        return []
    out = []
    for topic in sorted(t for t in root.iterdir() if t.is_dir() and not t.name.startswith((".", "_"))):
        out.extend((topic.name, p) for p in sorted(topic.iterdir())
                   if p.is_dir() and not p.name.startswith((".", "_")))
    return out


def _on_model_change(old: str, new: str) -> None:
    from src.ingest.vectorstore import reset_index
    reset_index()  # old vectors are useless without the old model; new papers index with the new one right away
    start(f"{old} was retired; re-indexing with {new}")


def start(reason: str = "") -> bool:
    """Start the re-index in a background thread (no-op if one is running)."""
    global _running
    with _lock:
        if _running:
            return False
        _running = True
    threading.Thread(target=_run, args=(reason,), daemon=True, name="auto-reindex").start()
    return True


def resume_if_pending() -> None:
    try:
        if _pending():
            logger.info("Resuming the automatic re-index after an embedding model change")
            start("resuming the re-index after an embedding model change")
    except Exception as e:
        logger.warning("Could not check for a pending re-index: %s", e)


def _retry_later() -> None:
    timer = threading.Timer(RETRY_LATER_SECONDS, resume_if_pending)
    timer.daemon = True
    timer.start()


def _run(reason: str) -> None:
    global _running, _status
    ok = False
    try:
        job = report_jobs.create("*", kind="ingest")
        while job is None:
            _status = "re-index waiting for another Library job to finish"
            time.sleep(JOB_WAIT_SECONDS)
            job = report_jobs.create("*", kind="ingest")
        while True:
            result = _reindex(job["id"], reason)
            if result != "restart":
                ok = result == "done"
                break
            reason = "the embedding model changed again; restarting the re-index"
    except Exception as e:
        logger.exception("Automatic re-index failed")
        if "job" in locals() and job:
            report_jobs.update(job["id"], status="failed", error=str(e)[:500])
    finally:
        _status = ""
        with _lock:
            _running = False
    if not ok:
        _retry_later()


def _reindex(jid: str, reason: str) -> str:
    """Index every paper folder that has no chunks yet. Returns 'done', 'failed' or 'restart'."""
    global _status
    from src.ingest.vectorstore import add_documents, get_embedding_meta, reset_index

    model = active_embedding_model()
    meta = get_embedding_meta()
    if meta and meta["model"] != model:
        reset_index()  # interrupted between picking the model and clearing the index
    done = _indexed()
    todo = [(t, p) for t, p in _paper_dirs() if (t, p.name) not in done]
    logger.info("Automatic re-index with %s: %d papers to index (%d already done)", model, len(todo), len(done))
    report_jobs.update(jid, stage=f"re-indexing with {model}", total=len(todo), done=0, current=reason)
    for i, (topic, path) in enumerate(todo):
        if active_embedding_model() != model:
            return "restart"
        _status = f"re-indexing with {model}: {i}/{len(todo)} papers"
        report_jobs.update(jid, done=i, current=f"{topic}/{path.name}")
        for attempt in range(PAPER_RETRIES):
            try:
                if path.is_dir():  # may have been deleted meanwhile
                    docs = load_paper(path, topic)
                    if docs:
                        add_documents(chunk_documents(docs))
                break
            except QuotaExhausted as e:
                report_jobs.update(jid, status="failed", error=f"{e} — the re-index resumes later"[:500])
                return "failed"
            except LLMError as e:
                if attempt == PAPER_RETRIES - 1:
                    report_jobs.update(jid, status="failed",
                                       error=f"{topic}/{path.name}: {e} — the re-index resumes later"[:500])
                    return "failed"
                logger.warning("Re-index of %s/%s failed (%s); retrying", topic, path.name, e)
                time.sleep(60 * (attempt + 1))
            except Exception as e:  # an unreadable paper must not stop the rest
                logger.warning("Re-index skipped %s/%s: %s", topic, path.name, e)
                report_jobs.update(jid, warning=f"{topic}/{path.name}: {e}"[:300])
                break
    _clear_pending()
    report_jobs.update(jid, status="completed", stage="done", done=len(todo),
                       current=f"{len(todo)} papers re-indexed with {model}")
    logger.info("Automatic re-index with %s finished", model)
    return "done"


on_model_change(_on_model_change)
