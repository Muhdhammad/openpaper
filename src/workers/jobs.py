"""Durable ingestion reservations and SQL-to-Celery delivery recovery."""

from datetime import timedelta, timezone
from hashlib import sha256
import logging
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import func, select

from src.core.config import CONFIG
from src.processing.extraction import extraction_profile, ingestion_profile
from src.core.models import IngestionJob, Paper, User, new_id, utc_now

logger = logging.getLogger("__main__" if __name__ == "__main__" else "src.jobs")
ACTIVE = ("queued", "processing", "retrying")


def aware(value):
    """Normalize timestamps returned by SQLite tests as well as PostgreSQL."""
    return value.replace(tzinfo=timezone.utc) if value is not None and value.tzinfo is None else value


def ensure_user(db, user_id: str) -> User:
    """Create an application identity only after external token verification."""
    from sqlalchemy.exc import IntegrityError

    user = db.get(User, user_id)
    if user is None:
        user = User(id=user_id)
        db.add(user)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()  # Concurrent first requests can create the same user.
            user = db.get(User, user_id)
    return user


def paper_payload(paper: Paper) -> dict:
    """Expose stable application IDs without revealing storage paths or other owners."""
    return {"id": paper.id, "file_name": paper.file_name, "status": paper.status,
            "chunks": paper.expected_chunks, "created_at": paper.created_at.isoformat()}


def job_payload(job: IngestionJob, paper: Paper) -> dict:
    """Keep the existing progress shape while removing internal artifact paths."""
    result = {key: value for key, value in (job.result or {}).items() if key != "artifacts"}
    return {"job_id": job.id, "document_id": paper.id, "file_name": paper.file_name,
            "status": job.status, "stage": job.stage, "progress": job.progress,
            "message": job.message, "attempts": job.attempts,
            "result": result or None, "updated_at": job.updated_at.isoformat()}


def reserve_upload(db, owner_id: str, source_hash: str, pdf_path: Path, file_name: str, force: bool = False):
    """Serialize per-owner reservations and deduplicate simultaneous identical uploads.

    The caller removes the newly staged file if a previous job is reused. The
    job and paper commit together before publishing anything to Redis.
    """
    ensure_user(db, owner_id)
    db.execute(select(User).where(User.id == owner_id).with_for_update()).scalar_one()
    profile = extraction_profile()
    fingerprint = ingestion_profile(profile)
    paper = db.scalar(select(Paper).where(
        Paper.owner_id == owner_id, Paper.source_sha256 == source_hash,
        Paper.collection == CONFIG.QDRANT_COLLECTION,
    ).with_for_update())
    if paper is not None:
        if paper.deleted_at is not None:
            raise HTTPException(409, "This paper is in Trash. Restore it or delete it permanently first.")
        active = db.scalar(select(IngestionJob).where(IngestionJob.document_id == paper.id, IngestionJob.status.in_(ACTIVE)))
        if active:
            db.commit()
            return active, paper, False
        if paper.status == "ready" and not force:
            if paper.ingestion_profile != fingerprint:
                raise HTTPException(409, "Extraction/index settings changed; explicitly rebuild this paper")
            previous = db.scalar(select(IngestionJob).where(IngestionJob.document_id == paper.id, IngestionJob.status == "complete").order_by(IngestionJob.created_at.desc()))
            if previous:
                db.commit()
                return previous, paper, False
    pending = db.scalar(select(func.count()).select_from(IngestionJob).where(IngestionJob.owner_id == owner_id, IngestionJob.status.in_(ACTIVE)))
    if pending >= CONFIG.INGESTION_MAX_PENDING_PER_USER:
        raise HTTPException(429, "Too many papers are waiting to ingest")
    recent = db.scalar(select(func.count()).select_from(IngestionJob).where(
        IngestionJob.owner_id == owner_id, IngestionJob.created_at > utc_now() - timedelta(hours=1)))
    if recent >= CONFIG.UPLOAD_LIMIT_PER_HOUR:
        raise HTTPException(429, "Upload rate limit reached; try again later")
    job_id = new_id()
    # A rebuild writes a new namespace, so old/in-flight queries cannot observe
    # a partially replaced version or a stale worker's late writes.
    index_id = sha256(f"openpaper:{owner_id}:{source_hash}:{job_id}".encode()).hexdigest()
    if paper is None:
        paper = Paper(
            owner_id=owner_id, source_sha256=source_hash,
            index_document_id=index_id,
            collection=CONFIG.QDRANT_COLLECTION, file_name=file_name,
            ingestion_profile=fingerprint,
        )
        db.add(paper)
        db.flush()
    replace_partial = paper.status in {"failed", "deleted"}
    paper.status, paper.expected_chunks, paper.ingestion_profile = "queued", 0, fingerprint
    paper.index_document_id = index_id
    job = IngestionJob(
        id=job_id, owner_id=owner_id, document_id=paper.id, index_document_id=index_id,
        # Relative paths work for both host CLI and Linux workers sharing data/.
        pdf_path=pdf_path.resolve().relative_to(CONFIG.UPLOAD_DIR.resolve()).as_posix(),
        extractor=profile.extractor, extraction_profile=profile.fingerprint,
        ingestion_profile=fingerprint, force=force or replace_partial,
    )
    db.add(job)
    db.commit()
    return job, paper, True


def publish_job(job_id: str) -> None:
    """Publish only an opaque durable job ID; SQL is the task's source of truth."""
    from src.workers.celery_app import celery_app

    celery_app.send_task("openpaper.ingest", args=[job_id], task_id=job_id)


def dispatch_pending(factory, publish=publish_job) -> int:
    """Republish queued/stale work after API, broker or worker interruption.

    Dispatch can be at least once. A worker's PostgreSQL job lock and completed
    status make duplicate deliveries harmless; heartbeat expiry never grants
    concurrent access to an already-locked running job.
    """
    now = utc_now()
    sent = 0
    with factory() as db:
        jobs = db.scalars(select(IngestionJob).where(IngestionJob.status.in_(ACTIVE)).order_by(IngestionJob.created_at).limit(500)).all()
        for job in jobs:
            if aware(job.available_at) > now:
                continue
            if job.status == "processing" and job.heartbeat_at and aware(job.heartbeat_at) > now - timedelta(seconds=CONFIG.INGESTION_STALE_SECONDS):
                continue
            if job.dispatched_at and aware(job.dispatched_at) > now - timedelta(seconds=30):
                continue
            try:
                publish(job.id)
            except Exception:
                logger.warning("Queue unavailable; durable job %s remains pending", job.id)
                break
            job.dispatched_at = now
            sent += 1
        db.commit()
    return sent
