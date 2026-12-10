"""Restore owned papers and durably finish permanent deletion."""

from datetime import timedelta
from hashlib import sha256
import logging
import re
from shutil import rmtree

from fastapi import HTTPException
from sqlalchemy import delete, or_, select, update

from src.core.config import CONFIG
from src.core.models import IngestionJob, Paper, PaperBookmark, PublicationCandidate, PublicationImport, User, utc_now
from src.workers.jobs import ACTIVE, aware, paper_payload

logger = logging.getLogger(__name__)
TRASH_RETENTION = timedelta(days=30)


def trash_contents(db, owner_id):
    imported_metadata = select(PublicationImport.paper_metadata).where(
        PublicationImport.document_id == Paper.id, PublicationImport.owner_id == owner_id,
    ).order_by(PublicationImport.created_at.desc()).limit(1).scalar_subquery()
    legacy_title = select(PublicationCandidate.title).join(PublicationImport).where(
        PublicationImport.document_id == Paper.id, PublicationImport.owner_id == owner_id,
    ).order_by(PublicationCandidate.id).limit(1).scalar_subquery()
    rows = db.execute(select(Paper, imported_metadata, legacy_title).where(
        Paper.owner_id == owner_id, Paper.collection == CONFIG.QDRANT_COLLECTION,
        Paper.status == "deleted", Paper.deleted_at > utc_now() - TRASH_RETENTION,
    ).order_by(Paper.deleted_at.desc())).all()
    return [{
        **paper_payload(paper), "title": title, **(metadata or {}), **(paper.bibliographic_metadata or {}),
        "deleted_at": aware(paper.deleted_at).isoformat(),
        "expires_at": (aware(paper.deleted_at) + TRASH_RETENTION).isoformat(),
        "can_restore": paper.trash_previous_status is not None,
    } for paper, metadata, title in rows]


def _lock_paper(db, owner_id, document_id):
    # Use the same owner → paper order as upload and acquisition.
    db.scalar(select(User).where(User.id == owner_id).with_for_update())
    paper = db.scalar(select(Paper).where(
        Paper.id == document_id, Paper.owner_id == owner_id, Paper.collection == CONFIG.QDRANT_COLLECTION,
    ).with_for_update().execution_options(populate_existing=True))
    if paper is None:
        raise HTTPException(404, "Paper not found")
    return paper


def move_to_trash(db, owner_id, document_id):
    paper = _lock_paper(db, owner_id, document_id)
    if paper.status == "deleted":
        if paper.deleted_at is None:
            raise HTTPException(404, "Paper not found")
        return
    active = db.scalar(select(IngestionJob.id).where(
        IngestionJob.document_id == paper.id, IngestionJob.status.in_(ACTIVE),
    ).limit(1))
    if active:
        raise HTTPException(409, "Wait for this paper's ingestion to finish before deleting it")
    paper.trash_previous_status, paper.status, paper.deleted_at = paper.status, "deleted", utc_now()
    db.commit()


def restore_paper(db, owner_id, document_id):
    paper = _lock_paper(db, owner_id, document_id)
    if paper.status != "deleted" or paper.deleted_at is None:
        raise HTTPException(404, "Paper not found in Trash")
    if paper.trash_previous_status is None or aware(paper.deleted_at) + TRASH_RETENTION <= utc_now():
        raise HTTPException(409, "This paper can no longer be restored")
    paper.status, paper.deleted_at, paper.trash_previous_status = paper.trash_previous_status, None, None
    db.commit()


def _delete_files(paper, jobs):
    if not jobs:
        return
    from src.processing.preprocessing import processed_output_directory

    owner_directory = sha256(paper.owner_id.encode()).hexdigest()[:24]
    upload_root = CONFIG.UPLOAD_DIR.resolve() / owner_directory
    processed_root = CONFIG.PROCESSED_DIR.resolve() / owner_directory
    for job in jobs:
        source = (CONFIG.UPLOAD_DIR.resolve() / job.pdf_path).resolve()
        if not source.is_relative_to(upload_root) or source.suffix.lower() != ".pdf":
            raise ValueError("Stored PDF path is outside the paper owner's upload directory")
        if job.extractor in {"docling", "grobid"} and re.fullmatch(r"[a-f0-9]{64}", job.extraction_profile):
            profile_root = processed_root / f"{job.extractor}-{job.extraction_profile[:16]}"
            artifact = processed_output_directory(source, profile_root, document_id=paper.source_sha256).resolve()
            if artifact.parent != profile_root or not artifact.is_relative_to(processed_root):
                raise ValueError("Processed PDF path is outside the paper owner's artifact directory")
            if artifact.is_dir():
                rmtree(artifact)
        source.unlink(missing_ok=True)


def purge_paper(db, index, owner_id, document_id, *, expired_only=False):
    paper = _lock_paper(db, owner_id, document_id)
    if paper.status != "deleted" or paper.deleted_at is None:
        if expired_only:
            return
        raise HTTPException(404, "Paper not found in Trash")
    if expired_only and paper.trash_previous_status is not None and aware(paper.deleted_at) + TRASH_RETENTION > utc_now():
        return
    if paper.trash_previous_status is not None:
        # Disable restore durably before removing any bytes or index generations.
        paper.trash_previous_status = None
        db.commit()
        paper = _lock_paper(db, owner_id, document_id)
    jobs = db.scalars(select(IngestionJob).where(IngestionJob.document_id == paper.id)).all()
    try:
        for generation in {paper.index_document_id, *(job.index_document_id for job in jobs)}:
            index.delete_by_document_id(generation)
        _delete_files(paper, jobs)
        import_ids = select(PublicationImport.id).where(PublicationImport.document_id == paper.id)
        db.execute(delete(PaperBookmark).where(PaperBookmark.owner_id == owner_id,
            or_(PaperBookmark.source_key == f"document:{paper.id}", PaperBookmark.import_id.in_(import_ids))))
        db.execute(update(PublicationCandidate).where(PublicationCandidate.import_id.in_(import_ids)).values(import_id=None))
        db.execute(delete(PublicationImport).where(PublicationImport.document_id == paper.id))
        db.execute(delete(IngestionJob).where(IngestionJob.document_id == paper.id))
        db.delete(paper)
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.exception("Trash cleanup failed for paper %s", document_id)
        raise HTTPException(503, "Permanent deletion is pending. OpenPaper will retry cleanup.") from exc


def purge_expired(factory, index):
    with factory() as db:
        pending = db.execute(select(Paper.id, Paper.owner_id).where(
            Paper.collection == CONFIG.QDRANT_COLLECTION, Paper.status == "deleted", Paper.deleted_at.is_not(None),
            or_(Paper.deleted_at <= utc_now() - TRASH_RETENTION, Paper.trash_previous_status.is_(None)),
        ).order_by(Paper.deleted_at).limit(20)).all()
    for document_id, owner_id in pending:
        with factory() as db:
            try:
                purge_paper(db, index, owner_id, document_id, expired_only=True)
            except HTTPException as exc:
                if exc.status_code not in {404, 503}:
                    raise
