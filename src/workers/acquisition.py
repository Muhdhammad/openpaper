"""Recoverable exact-version acquisition tasks feeding the existing ingestion queue."""

from datetime import timedelta
from hashlib import sha256
import logging
import requests

from sqlalchemy import select

from src.discovery.arxiv import ArxivClient, version_id
from src.core.config import CONFIG
from src.core.database import advisory_lock, session_factory
from src.core.models import IngestionJob, PublicationCandidate, PublicationImport, ResearchRun, utc_now
from src.processing.extraction import extraction_profile, ingestion_profile
from src.utils import file_sha256
from src.workers.celery_app import celery_app
from src.workers.jobs import aware, publish_job, reserve_upload

logger = logging.getLogger("__main__" if __name__ == "__main__" else "src.acquisition")
ACTIVE = {"queued", "acquiring", "retrying"}


def publish_import(import_id):
    """Publish only an approved SQL import ID, never a remote URL or model input."""
    celery_app.send_task("openpaper.acquire", args=[import_id], task_id="acquire-" + import_id)


def dispatch_imports(factory, publish=publish_import):
    """Recover unpublished acquisitions and refresh aggregate import readiness."""
    now, sent = utc_now(), 0
    with factory() as db:
        records = db.scalars(select(PublicationImport).where(PublicationImport.status.in_(ACTIVE)).order_by(PublicationImport.created_at).limit(100)).all()
        for record in records:
            if aware(record.available_at) > now or record.dispatched_at and aware(record.dispatched_at) > now - timedelta(seconds=30):
                continue
            if record.status == "acquiring" and record.heartbeat_at and aware(record.heartbeat_at) > now - timedelta(seconds=CONFIG.INGESTION_STALE_SECONDS):
                continue
            try:
                publish(record.id)
            except Exception:
                break  # The SQL outbox remains intact while Redis is unavailable.
            record.dispatched_at = now
            sent += 1
        db.commit()
    refresh_imports(factory)
    return sent


def refresh_imports(factory):
    """Derive ready/failed status from verified ingestion, never partial vectors."""
    with factory.begin() as db:
        imports = db.scalars(select(PublicationImport).where(PublicationImport.status == "ingesting")).all()
        for imported in imports:
            job = db.get(IngestionJob, imported.job_id)
            if job and job.status in {"complete", "failed"}:
                imported.status = "ready" if job.status == "complete" else "failed"
                imported.message = "Paper is ready" if job.status == "complete" else job.message
        db.flush()
        runs = db.scalars(select(ResearchRun).where(ResearchRun.workflow == "discover", ResearchRun.status == "importing")).all()
        for run in runs:
            selected = db.scalars(select(PublicationImport).join(PublicationCandidate, PublicationCandidate.import_id == PublicationImport.id).where(PublicationCandidate.run_id == run.id)).all()
            if selected and all(item.status in {"ready", "failed"} for item in selected):
                ready = sum(item.status == "ready" for item in selected)
                run.status = "complete" if ready else "failed"
                run.message = f"{ready}/{len(selected)} selected papers ready; {len(selected)-ready} failed"


def acquire(import_id, *, factory=None, source=None, publisher=publish_job, lock=advisory_lock):
    """Download one approved version, then idempotently reserve its normal job."""
    factory = factory or session_factory()
    with lock(f"openpaper:acquire:{import_id}", wait=False) as acquired:
        if not acquired:
            return
        with factory() as db:
            imported = db.get(PublicationImport, import_id)
            if imported is None or imported.status not in ACTIVE or aware(imported.available_at) > utc_now():
                return
            if not imported.approved_at or not CONFIG.ARXIV_IMPORT_ENABLED:
                imported.status, imported.message = "failed", "Import is not approved or imports are disabled"
                db.commit()
                return
            if imported.attempts >= CONFIG.INGESTION_MAX_RETRIES + 1:
                imported.status, imported.message = "failed", "Acquisition retry budget exhausted"
                db.commit()
                return
            imported.attempts += 1
            imported.status, imported.message, imported.heartbeat_at = "acquiring", "Downloading approved arXiv version", utc_now()
            db.commit()
            owner, identifier, attempt = imported.owner_id, imported.arxiv_id, imported.attempts
            expected_profile, extractor = imported.ingestion_profile, imported.extractor
            expected_hash = imported.source_sha256
            folder = CONFIG.UPLOAD_DIR / sha256(owner.encode()).hexdigest()[:24]
            destination = folder / f"arxiv-{import_id}.pdf"
        transport = source or ArxivClient()
        try:
            version_id(identifier)
            if ingestion_profile(extraction_profile(extractor)) != expected_profile or extractor != CONFIG.PDF_EXTRACTOR:
                raise ValueError("Extraction configuration changed after approval")
            if not destination.is_file():
                transport.download(identifier, destination)
            if destination.stat().st_size > CONFIG.MAX_UPLOAD_MB * 1024 * 1024:
                raise ValueError("Staged paper exceeds size limit")
            with destination.open("rb") as handle:
                if handle.read(5) != b"%PDF-":
                    raise ValueError("Staged paper is not a valid PDF")
            digest = file_sha256(destination)
            if expected_hash and expected_hash != digest:
                raise ValueError("Previously acquired source changed on disk")
            with factory() as db:
                job, paper, created = reserve_upload(db, owner, digest, destination, identifier.replace("/", "_") + ".pdf")
                record = db.get(PublicationImport, import_id)
                record.status, record.message = "ingesting", "Download complete; queued for ingestion"
                record.job_id, record.document_id = job.id, paper.id
                record.source_path = job.pdf_path
                record.source_sha256 = digest
                db.commit()
            if not created and destination.resolve() != (CONFIG.UPLOAD_DIR / job.pdf_path).resolve():
                destination.unlink(missing_ok=True)
            try:
                publisher(job.id)
            except Exception:
                logger.warning("Ingestion job %s saved; dispatcher will recover delivery", job.id)
            refresh_imports(factory)
        except Exception as exc:
            transient = getattr(exc, "retryable", False) or isinstance(exc, (requests.Timeout, requests.ConnectionError)) or getattr(exc, "status_code", None) == 429
            with factory.begin() as db:
                record = db.get(PublicationImport, import_id)
                retry = transient and attempt <= CONFIG.INGESTION_MAX_RETRIES
                record.status = "retrying" if retry else "failed"
                record.message = "Temporary download failure; retry scheduled" if retry else f"Paper acquisition failed ({type(exc).__name__}); see server logs"
                record.available_at = utc_now() + timedelta(seconds=10 * 2 ** (attempt - 1))
                record.dispatched_at = None
            logger.warning("Acquisition failed import=%s error_type=%s", import_id, type(exc).__name__)
        finally:
            if source is None:
                transport.close()


@celery_app.task(name="openpaper.acquire")
def acquire_task(import_id):
    """Keep download work off the HTTP/graph request path."""
    acquire(import_id)
