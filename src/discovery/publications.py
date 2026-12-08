"""Owned approval records, paper progress and selected-ready scope resolution."""

from datetime import datetime, timedelta

from fastapi import HTTPException
from sqlalchemy import func, select

from src.core.config import CONFIG
from src.core.models import IngestionJob, Paper, PublicationCandidate, PublicationImport, ResearchRun, User, utc_now
from src.discovery.arxiv import paper_urls
from src.processing.extraction import extraction_profile, ingestion_profile
from src.workers.jobs import aware


def _with_ingestion_progress(statement):
    """Keep imports in the result even before they have a job or paper."""
    return statement.outerjoin(
        IngestionJob, IngestionJob.id == PublicationImport.job_id,
    ).outerjoin(Paper, Paper.id == PublicationImport.document_id)


def candidate_payload(db, candidate, *, loaded=None):
    """Expose metadata and truthful per-paper progress without internal paths."""
    if loaded is None:
        imported = db.get(PublicationImport, candidate.import_id) if candidate.import_id else None
        job = db.get(IngestionJob, imported.job_id) if imported and imported.job_id else None
        paper = db.get(Paper, imported.document_id) if imported and imported.document_id else None
    else:
        imported, job, paper = loaded
    ready = bool(paper and paper.status == "ready" and job and job.status == "complete")
    status = "ready" if ready else (job.status if job else imported.status if imported else "available")
    if paper and paper.status in {"deleted", "failed"}:
        status = paper.status
    details = candidate.discovery_metadata or {}
    links = paper_urls(candidate.arxiv_id) if candidate.arxiv_id else {
        "abstract_url": f"https://www.semanticscholar.org/paper/{candidate.scholar_id}", "pdf_url": None}
    return {"id": candidate.id, "arxiv_id": candidate.arxiv_id, "title": candidate.title,
        "abstract": candidate.abstract, "authors": candidate.authors,
        "first_submitted": candidate.published.isoformat() if candidate.published else None,
        "updated": candidate.updated.isoformat() if candidate.updated else None,
        "year": details.get("year"), "origins": details.get("origins", ["arXiv"]),
        "citation_count": details.get("citations"), "importable": bool(candidate.arxiv_id),
        "indexed_stats": {key: job.result[key] for key in ("pages", "chunks", "tables", "figures", "formulas", "summary")
                          if ready and job.result and key in job.result},
        "relevant": candidate.relevant, "selected": bool(candidate.import_id),
        "import_id": candidate.import_id, "document_id": paper.id if paper else None,
        "job_id": job.id if job else None, "status": status, "progress": 100 if ready else job.progress if job else 0,
        "stage": job.stage if job else imported.status if imported else "discovered",
        "message": job.message if job else imported.message if imported else "Select to approve download and ingestion",
        "ready_seconds": max(0, (aware(job.updated_at) - aware(imported.approved_at)).total_seconds()) if ready and job and imported else None,
        **links}


def candidate_payloads(db, candidates):
    """Batch progress joins so a ten-card poll does not issue thirty lookups."""
    ids = [candidate.import_id for candidate in candidates if candidate.import_id]
    statement = select(PublicationImport, IngestionJob, Paper).where(PublicationImport.id.in_(ids))
    rows = db.execute(_with_ingestion_progress(statement)).all() if ids else []
    loaded = {imported.id: (imported, job, paper) for imported, job, paper in rows}
    return [candidate_payload(db, candidate, loaded=loaded.get(candidate.import_id, (None, None, None))) for candidate in candidates]


def store_candidates(db, run_id, papers):
    """Merge rediscoveries by verified version or Semantic Scholar paper ID."""
    records = []
    for item in papers:
        arxiv_id, scholar_id = item.get("arxiv_id"), item.get("scholar_id")
        scoped = select(PublicationCandidate).where(PublicationCandidate.run_id == run_id)
        record = db.scalar(scoped.where(PublicationCandidate.arxiv_id == arxiv_id)) if arxiv_id else None
        scholar = db.scalar(scoped.where(PublicationCandidate.scholar_id == scholar_id)) if scholar_id else None
        if record is not None and scholar is not None and record != scholar:
            # A later lookup can connect two previously independent discovery hits.
            # Merge before review/approval, preserving the verified version's card ID.
            details = dict(scholar.discovery_metadata or {})
            origins = details.get("origins", []) + (record.discovery_metadata or {}).get("origins", [])
            record.discovery_metadata = {**details, **(record.discovery_metadata or {}), "origins": list(dict.fromkeys(origins))}
            record.relevant = record.relevant or scholar.relevant
            if scholar in records:
                records.remove(scholar)
            db.delete(scholar)
            db.flush()
        elif record is None:
            record = scholar
        if record is None:
            record = PublicationCandidate(run_id=run_id, title=item["title"], abstract=item["abstract"], authors=item["authors"])
            db.add(record)
        if arxiv_id and not record.arxiv_id:
            record.arxiv_id = arxiv_id
            record.published = datetime.fromisoformat(item["published"])
            record.updated = datetime.fromisoformat(item["updated"])
        if scholar_id and not record.scholar_id:
            record.scholar_id = scholar_id
        details = dict(record.discovery_metadata or {})
        details.update({k: item[k] for k in ("year", "citations") if item.get(k) is not None})
        details["origins"] = list(dict.fromkeys(details.get("origins", []) + item.get("origins", ["arXiv"])))
        record.discovery_metadata = details
        db.flush()
        if record not in records:
            records.append(record)
    return records


def approve_candidates(db, run, selected_ids):
    """Reserve exact-version imports only from validated relevant selection cards."""
    if not CONFIG.ARXIV_IMPORT_ENABLED:
        raise HTTPException(503, "arXiv imports are disabled")
    ids = sorted(set(selected_ids))
    if not 1 <= len(ids) <= CONFIG.ARXIV_IMPORT_LIMIT:
        raise HTTPException(422, f"Select between one and {CONFIG.ARXIV_IMPORT_LIMIT} papers")
    state = dict(run.flow_state)
    previous = state.get("approved_ids")
    if previous is not None:
        if previous != ids:
            raise HTTPException(409, "This discovery already has a different approved selection")
        return
    if run.status != "awaiting_selection":
        raise HTTPException(409, "This research run is not waiting for paper selection")
    if "candidate_order" in state and not set(ids).issubset(state["candidate_order"]):
        raise HTTPException(404, "A selected discovery result was not found")
    candidates = db.scalars(select(PublicationCandidate).where(PublicationCandidate.run_id == run.id, PublicationCandidate.relevant.is_(True), PublicationCandidate.id.in_(ids))).all()
    if {c.id for c in candidates} != set(ids):
        raise HTTPException(404, "A selected discovery result was not found")
    if any(not c.arxiv_id for c in candidates):
        raise HTTPException(422, "Automatic import requires a verified arXiv PDF for each selected paper")
    # Serialize quota checks and duplicate versions across simultaneous approvals.
    db.scalar(select(User).where(User.id == run.owner_id).with_for_update())
    active = db.scalar(select(func.count()).select_from(PublicationImport).where(PublicationImport.owner_id == run.owner_id, PublicationImport.status.in_(["queued", "acquiring", "retrying", "ingesting"])))
    recent = db.scalar(select(func.count()).select_from(PublicationImport).where(PublicationImport.owner_id == run.owner_id,
        PublicationImport.created_at > utc_now() - timedelta(hours=1)))
    profile = extraction_profile()
    for candidate in candidates:
        imported = db.scalar(select(PublicationImport).where(PublicationImport.owner_id == run.owner_id, PublicationImport.arxiv_id == candidate.arxiv_id))
        if imported is None:
            if active >= CONFIG.INGESTION_MAX_PENDING_PER_USER or recent >= CONFIG.UPLOAD_LIMIT_PER_HOUR:
                raise HTTPException(429, "Too many approved paper imports; wait before approving more")
            imported = PublicationImport(owner_id=run.owner_id, arxiv_id=candidate.arxiv_id,
                extractor=profile.extractor, ingestion_profile=ingestion_profile(profile))
            db.add(imported)
            db.flush()
            active, recent = active + 1, recent + 1
        elif imported.status == "ready" and imported.document_id:
            previous_paper = db.get(Paper, imported.document_id)
            if previous_paper and previous_paper.status == "deleted":
                if active >= CONFIG.INGESTION_MAX_PENDING_PER_USER:
                    raise HTTPException(429, "Too many papers are waiting to import")
                # This new explicit approval can restore a deliberately deleted
                # version without silently rebuilding a still-ready library.
                imported.status, imported.attempts, imported.dispatched_at = "queued", 0, None
                imported.job_id, imported.document_id = None, None
                imported.available_at, imported.approved_at = utc_now(), utc_now()
                imported.extractor, imported.ingestion_profile = profile.extractor, ingestion_profile(profile)
                active += 1
        candidate.import_id = imported.id
    state["approved_ids"], state["approved_at"] = ids, utc_now().isoformat()
    run.flow_state = state


def approved_scope(db, owner_id, source_run_id, publication_ids=None):
    """Snapshot ready approved papers and disclose pending/failed selected exclusions."""
    source = db.scalar(select(ResearchRun).where(ResearchRun.id == str(source_run_id), ResearchRun.owner_id == owner_id, ResearchRun.workflow == "discover"))
    if source is None:
        raise HTTPException(404, "Discovery selection not found")
    statement = (
        select(PublicationCandidate, PublicationImport, IngestionJob, Paper)
        .join(PublicationImport, PublicationImport.id == PublicationCandidate.import_id)
        .where(PublicationCandidate.run_id == source.id, PublicationImport.owner_id == owner_id)
    )
    rows = db.execute(_with_ingestion_progress(statement)).all()
    if publication_ids is not None:
        ids = {str(value) for value in publication_ids}
        if not ids.issubset({candidate.id for candidate, _, _, _ in rows}):
            raise HTTPException(404, "A selected approved paper was not found")
        rows = [row for row in rows if row[0].id in ids]
    papers, included, excluded = [], [], []
    for candidate, imported, job, paper in rows:
        row = candidate_payload(db, candidate, loaded=(imported, job, paper))
        if row["status"] == "ready" and paper and paper.status == "ready" and paper.owner_id == owner_id and paper.collection == CONFIG.QDRANT_COLLECTION:
            papers.append(paper)
            included.append({"publication_id": candidate.id, "document_id": paper.id, "title": candidate.title})
        else:
            excluded.append({"publication_id": candidate.id, "title": candidate.title, "status": "unavailable" if row["status"] == "ready" else row["status"]})
    return papers, {"included_papers": included, "excluded_papers": excluded, "snapshot_at": utc_now().isoformat()}


def disclose_scope(result, report):
    """Persist selected-paper omissions in the saved answer as well as API metadata."""
    if report is None:
        return result
    excluded = report.get("excluded_papers", [])
    answer = result["answer"]
    if excluded:
        answer += "\n\nSelected papers excluded from this answer: " + "; ".join(item["title"][:120] + " (" + item["status"] + ")" for item in excluded) + ". Ask again or resume a pending question when more papers are ready."
    return {**result, "answer": answer, "scope": report}
