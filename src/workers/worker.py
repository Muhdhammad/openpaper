"""Execute idempotent ingestion jobs with durable progress and bounded retries."""

from contextlib import contextmanager
from datetime import timedelta
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import logging
from threading import Event, Thread

from sqlalchemy import update

from src.core.config import CONFIG
from src.core.database import advisory_lock, session_factory
from src.core.models import IngestionJob, Paper, utc_now
from src.processing.extraction import extraction_profile, ingestion_profile
from src.workers.celery_app import celery_app
from src.workers.jobs import ACTIVE, aware

logger = logging.getLogger("__main__" if __name__ == "__main__" else "src.worker")


@lru_cache(maxsize=1)
def dependencies():
    """Load embedding models once per worker process, never into the dispatcher."""
    from src.indexing.ingestion import build_dependencies
    return build_dependencies()


@contextmanager
def heartbeat(factory, job_id: str):
    """Keep extraction alive in SQL even when a parser emits no progress events."""
    stopped = Event()

    def pulse():
        """Use a separate session; ORM sessions cannot cross worker threads."""
        while not stopped.wait(CONFIG.INGESTION_HEARTBEAT_SECONDS):
            try:
                with factory.begin() as db:
                    db.execute(update(IngestionJob).where(IngestionJob.id == job_id, IngestionJob.status == "processing").values(heartbeat_at=utc_now()))
            except Exception:
                logger.exception("Heartbeat failed for job %s", job_id)

    thread = Thread(target=pulse, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join(timeout=2)


def run_job(job_id: str, *, factory=None, services=None) -> None:
    """Claim one durable job, verify its final index, and commit readiness last.

    A redelivery can finish from an already-verified index after a crash between
    vector upload and the final SQL commit. It does not need to repeat parsing.
    """
    from src.indexing.batch_ingestion import is_transient_error
    from src.indexing.ingestion import ingest_pdf_to_qdrant

    factory = factory or session_factory()
    with advisory_lock(f"openpaper:job:{job_id}", wait=False) as acquired:
        if not acquired:
            return
        with factory() as db:
            job = db.get(IngestionJob, job_id)
            if job is None or job.status not in ACTIVE:
                return
            if aware(job.available_at) > utc_now():
                return
            paper = db.get(Paper, job.document_id)
            if paper is None or paper.owner_id != job.owner_id or paper.status == "deleted":
                job.status, job.message = "failed", "Document is no longer available"
                db.commit()
                return
            if paper.collection != CONFIG.QDRANT_COLLECTION:
                job.status, job.stage, job.message = "failed", "failed", "Worker collection changed; submit a new import"
                paper.status = "failed"
                db.commit()
                return
            if job.attempts >= CONFIG.INGESTION_MAX_RETRIES + 1:
                job.status, job.stage, job.message = "failed", "failed", "Ingestion retry budget exhausted"
                paper.status = "failed"
                db.commit()
                return
            job.attempts += 1
            job.status, job.stage, job.message = "processing", "preparing", "Preparing paper"
            job.heartbeat_at = utc_now()
            paper.status = "processing"
            db.commit()
            # Copy values before using other sessions for progress updates.
            path = (CONFIG.UPLOAD_DIR / job.pdf_path).resolve()
            if not path.is_relative_to(CONFIG.UPLOAD_DIR.resolve()):
                job.status, job.stage, job.message = "failed", "failed", "Invalid staged source path"
                paper.status = "failed"
                db.commit()
                return
            name, owner = paper.file_name, job.owner_id
            index_id, requested_profile = job.index_document_id, job.ingestion_profile
            extractor, extraction_id, force, attempt = job.extractor, job.extraction_profile, job.force, job.attempts

        def progress(stage: str, percent: int, message: str):
            """Progress 100 is reserved for verified SQL readiness, not parser completion."""
            with factory.begin() as db:
                db.execute(update(IngestionJob).where(IngestionJob.id == job_id, IngestionJob.attempts == attempt, IngestionJob.status == "processing").values(
                    stage=stage, progress=min(percent, 99), message=message, heartbeat_at=utc_now(),
                ))

        try:
            with heartbeat(factory, job_id):
                profile = extraction_profile(extractor)
                if profile.fingerprint != extraction_id or ingestion_profile(profile) != requested_profile:
                    raise ValueError("Ingestion configuration changed after enqueue; submit a new job")
                from src.utils import file_sha256
                with factory() as db:
                    if file_sha256(path) != db.get(Paper, db.get(IngestionJob, job_id).document_id).source_sha256:
                        raise ValueError("Staged source PDF changed after upload")
                dense, sparse, index = services or dependencies()
                if index.collection_name != CONFIG.QDRANT_COLLECTION:
                    raise ValueError("Worker collection does not match the configured library")
                existing = index.document_index_status(index_id, requested_profile)
                if existing and existing["complete"] and (attempt > 1 or not force):
                    result = {"document_id": index_id, "chunks": existing["indexed_chunks"], "status": "already_indexed", "ingestion_profile": requested_profile}
                else:
                    result = ingest_pdf_to_qdrant(
                        path, file_name=name, dense_embed=dense, sparse_embed=sparse,
                        vectordb=index, progress_callback=progress, force=force or attempt > 1,
                        reuse_processed=True, extractor=extractor,
                        index_document_id=index_id, owner_id=owner,
                        processed_root=CONFIG.PROCESSED_DIR / sha256(owner.encode()).hexdigest()[:24],
                    ).to_dict()
                    summary_path = result.get("artifacts", {}).get("summary")
                    if summary_path:
                        try:
                            # The exporter puts the generated prose after a heading and provenance note.
                            summary = Path(summary_path).read_text(encoding="utf-8").split("\n\n", 2)[-1].strip()
                            result["summary"] = summary[:4000]
                        except OSError:
                            logger.warning("Navigation summary unavailable for job %s", job_id)
                verified = index.document_index_status(index_id, requested_profile)
                if not verified or not verified["complete"] or verified["indexed_chunks"] != result["chunks"]:
                    raise RuntimeError("Index profile/chunk verification failed")
            with factory.begin() as db:
                job = db.get(IngestionJob, job_id)
                paper = db.get(Paper, job.document_id)
                if job.attempts != attempt or job.status != "processing" or paper.index_document_id != index_id:
                    return  # A superseded attempt cannot publish its generation.
                paper.status, paper.expected_chunks = "ready", verified["indexed_chunks"]
                job.status, job.stage, job.progress = "complete", "complete", 100
                job.result, job.message = result, "Paper is ready"
                job.heartbeat_at = utc_now()
        except Exception as exc:
            logger.exception("Ingestion job %s failed", job_id)
            retry = attempt <= CONFIG.INGESTION_MAX_RETRIES and is_transient_error(exc)
            with factory.begin() as db:
                job = db.get(IngestionJob, job_id)
                paper = db.get(Paper, job.document_id)
                if job.attempts != attempt or job.status != "processing":
                    return
                job.status, paper.status = ("retrying", "queued") if retry else ("failed", "failed")
                job.stage = "retrying" if retry else "failed"
                job.message = "Temporary ingestion failure; retry scheduled" if retry else f"Ingestion failed ({type(exc).__name__}); see server logs"
                job.available_at = utc_now() + timedelta(seconds=min(10 * 2 ** (attempt - 1), 60))
                job.dispatched_at = None


@celery_app.task(name="openpaper.ingest")
def ingest_task(job_id: str) -> None:
    """Keep the broker payload small and delegate retries/readiness to SQL state."""
    run_job(job_id)
