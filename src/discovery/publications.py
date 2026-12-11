"""Owned approval records, paper progress and selected-ready scope resolution."""

from datetime import datetime, timedelta
import re
from urllib.parse import quote

from fastapi import HTTPException
from sqlalchemy import func, select

from src.core.config import CONFIG
from src.core.models import IngestionJob, Paper, PaperBookmark, PublicationCandidate, PublicationImport, ResearchRun, User, utc_now
from src.discovery.arxiv import paper_urls
from src.discovery.paper_search import GOOGLE_SCHOLAR_ID, _arxiv_base, open_access_url, paper_doi, within_years
from src.processing.extraction import extraction_profile, ingestion_profile
from src.retrieval.retriever import RetrievalError
from src.workers.jobs import aware, paper_payload


def _with_ingestion_progress(statement):
    """Keep imports in the result even before they have a job or paper."""
    return statement.outerjoin(
        IngestionJob, IngestionJob.id == PublicationImport.job_id,
    ).outerjoin(Paper, Paper.id == PublicationImport.document_id)


def _import_progress(imported, job, paper):
    ready = bool(paper and paper.status == "ready" and job and job.status == "complete")
    status = "ready" if ready else (job.status if job else imported.status if imported else "available")
    if paper and paper.status in {"deleted", "failed"}:
        status = paper.status
    return {
        "indexed_stats": {key: job.result[key] for key in ("pages", "chunks", "tables", "figures", "formulas", "summary")
                          if ready and job.result and key in job.result},
        "import_id": imported.id if imported else None, "document_id": paper.id if paper else None,
        "job_id": job.id if job else None, "status": status, "progress": 100 if ready else job.progress if job else 0,
        "stage": job.stage if job else imported.status if imported else "discovered",
        "message": job.message if job else imported.message if imported else None,
        "ready_seconds": max(0, (aware(job.updated_at) - aware(imported.approved_at)).total_seconds()) if ready else None,
    }


def _candidate_metadata(candidate):
    details = candidate.discovery_metadata or {}
    doi = paper_doi(details.get("doi"))
    openalex_id = details.get("openalex_id") or ""
    google_cluster = details.get("google_scholar_cluster") or ""
    if candidate.arxiv_id:
        links = paper_urls(candidate.arxiv_id)
    elif candidate.scholar_id:
        links = {"abstract_url": f"https://www.semanticscholar.org/paper/{candidate.scholar_id}", "pdf_url": None}
    elif doi:
        links = {"abstract_url": f"https://doi.org/{quote(doi, safe='/')}", "pdf_url": None}
    elif re.fullmatch(r"W\d+", openalex_id):
        links = {"abstract_url": f"https://openalex.org/{openalex_id}", "pdf_url": None}
    elif GOOGLE_SCHOLAR_ID.fullmatch(details.get("google_scholar_id") or ""):
        query = f"cluster={google_cluster}" if re.fullmatch(r"\d{1,24}", google_cluster) else f"q={quote(candidate.title, safe='')}"
        links = {"abstract_url": f"https://scholar.google.com/scholar?{query}", "pdf_url": None}
    else:
        links = {"abstract_url": None, "pdf_url": None}
    if not links["pdf_url"]:
        links["pdf_url"] = open_access_url(details.get("oa_pdf_url"))
    links["open_full_text_url"] = open_access_url(details.get("oa_landing_url"))
    return {"arxiv_id": candidate.arxiv_id, "title": candidate.title,
        "abstract": candidate.abstract, "authors": candidate.authors,
        "first_submitted": candidate.published.isoformat() if candidate.published else None,
        "updated": candidate.updated.isoformat() if candidate.updated else None,
        "year": details.get("year"), "venue": details.get("venue"), "doi": details.get("doi"),
        "origins": details.get("origins", ["arXiv"]),
        "citation_count": details.get("citations"), "citation_source": details.get("citation_source"),
        "importable": bool(candidate.arxiv_id and not details.get("library_document_id")),
        **links}


def _bookmark_key(candidate):
    details = candidate.discovery_metadata or {}
    if candidate.arxiv_id:
        return f"arxiv:{candidate.arxiv_id}"
    if candidate.scholar_id:
        return f"scholar:{candidate.scholar_id}"
    if details.get("doi"):
        return f"doi:{details['doi']}"
    if not details.get("openalex_id") and details.get("google_scholar_id"):
        return f"google_scholar:{details['google_scholar_id']}"
    return f"openalex:{details.get('openalex_id') or candidate.id}"


def _load_imports(db, owner_id, ids):
    statement = select(PublicationImport, IngestionJob, Paper).where(
        PublicationImport.owner_id == owner_id, PublicationImport.id.in_(ids))
    rows = db.execute(_with_ingestion_progress(statement)).all() if ids else []
    return {imported.id: (imported, job, paper) for imported, job, paper in rows}


def candidate_payloads(db, owner_id, candidates):
    """Batch progress joins so a ten-card poll does not issue thirty lookups."""
    if not candidates:
        return []
    keys = [_bookmark_key(candidate) for candidate in candidates]
    bookmarks = db.scalars(select(PaperBookmark).where(
        PaperBookmark.owner_id == owner_id, PaperBookmark.source_key.in_(keys)))
    by_key = {bookmark.source_key: bookmark for bookmark in bookmarks}
    ids = {candidate.import_id for candidate in candidates if candidate.import_id}
    ids.update(bookmark.import_id for bookmark in by_key.values() if bookmark.import_id)
    loaded = _load_imports(db, owner_id, ids)
    library_ids = {c.discovery_metadata["library_document_id"] for c in candidates
                   if (c.discovery_metadata or {}).get("library_document_id")}
    owned = {p.id: p for p in db.scalars(select(Paper).where(
        Paper.owner_id == owner_id, Paper.collection == CONFIG.QDRANT_COLLECTION,
        Paper.id.in_(library_ids), Paper.status == "ready",
    ))} if library_ids else {}
    results = []
    for candidate, key in zip(candidates, keys):
        library_id = (candidate.discovery_metadata or {}).get("library_document_id")
        if library_id:
            if library_id in owned:
                results.append({**_candidate_metadata(candidate), **paper_payload(owned[library_id]),
                    "id": candidate.id, "document_id": library_id, "from_library": True, "origins": ["Library"]})
            continue
        bookmark = by_key.get(key)
        import_id = candidate.import_id or (bookmark.import_id if bookmark else None)
        results.append({
            **_candidate_metadata(candidate), **_import_progress(*loaded.get(import_id, (None, None, None))),
            "id": candidate.id, "relevant": candidate.relevant, "selected": bool(candidate.import_id),
            "bookmark_id": bookmark.id if bookmark else None,
        })
    return results


def store_candidates(db, run_id, papers):
    """Reuse candidate IDs across refinement, including Library and DOI matches."""
    records = []
    for item in papers:
        arxiv_id, scholar_id = item.get("arxiv_id"), item.get("scholar_id")
        scoped = select(PublicationCandidate).where(PublicationCandidate.run_id == run_id)
        record = db.scalar(scoped.where(PublicationCandidate.arxiv_id == arxiv_id)) if arxiv_id else None
        scholar = db.scalar(scoped.where(PublicationCandidate.scholar_id == scholar_id)) if scholar_id else None
        for field in ("library_document_id", "doi", "openalex_id", "google_scholar_id"):
            if record is None and item.get(field):
                record = db.scalar(scoped.where(PublicationCandidate.discovery_metadata[field].as_string() == item[field])
                                   .order_by(PublicationCandidate.id).limit(1))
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
            record = PublicationCandidate(run_id=run_id, title=item["title"], abstract=item.get("abstract", ""),
                                          authors=item.get("authors", []))
            db.add(record)
        if arxiv_id and not record.arxiv_id:
            record.arxiv_id = arxiv_id
            record.published = datetime.fromisoformat(item["published"])
            record.updated = datetime.fromisoformat(item["updated"])
        if scholar_id and not record.scholar_id:
            record.scholar_id = scholar_id
        details = dict(record.discovery_metadata or {})
        if item.get("year") is not None:
            details["year"] = item["year"]
        if item.get("venue"):
            details["venue"] = item["venue"]
        for field in ("doi", "openalex_id", "library_document_id", "google_scholar_id", "google_scholar_cluster"):
            if item.get(field):
                details[field] = item[field]
        for field in ("oa_pdf_url", "oa_landing_url"):
            if url := open_access_url(item.get(field)):
                details[field] = url
        if item.get("library_document_id"):
            record.title = item["title"]
        if not record.abstract and item.get("abstract"):
            record.abstract = item["abstract"]
        if not record.authors and item.get("authors"):
            record.authors = item["authors"]
        if item.get("citations") is not None and (details.get("citation_source") != "Semantic Scholar" or item.get("citation_source") == "Semantic Scholar"):
            details.update(citations=item["citations"], citation_source=item.get("citation_source"))
        details["origins"] = list(dict.fromkeys(details.get("origins", []) + item.get("origins", ["arXiv"])))
        record.discovery_metadata = details
        db.flush()
        if record not in records:
            records.append(record)
    return records


def _search_words(text):
    return set(re.findall(r"[^\W_]+", text.casefold()))


def library_discovery(db, owner_id, keywords, filters, external, retriever=None):
    """Find ready owned papers and replace external copies with their Library card."""
    documents = db.scalars(select(Paper).where(Paper.owner_id == owner_id,
        Paper.collection == CONFIG.QDRANT_COLLECTION, Paper.status == "ready")).all()
    if not documents:
        return external
    cards = {card["document_id"]: card for card in library_cards(db, owner_id)["papers"] if card.get("document_id")}
    low, high = filters.get("start_year"), filters.get("end_year")
    ready_by_index = {paper.index_document_id: paper.id for paper in documents}
    passages = {}
    if retriever is not None:
        try:
            points, _ = retriever.search(query=keywords[0], top_k=20, use_hybrid_search=True,
                                         document_ids=list(ready_by_index))
            for point in points:
                payload = point.payload or {}
                document_id = ready_by_index.get(payload.get("document_id"))
                if document_id:
                    passages.setdefault(document_id, (payload.get("text") or "")[:1600])
        except RetrievalError:
            # Metadata matching still works when the vector service is unavailable.
            pass

    stopwords = {"a", "an", "and", "for", "from", "in", "of", "on", "or", "the", "to", "with", "paper", "papers"}
    terms = set().union(*(_search_words(keyword) for keyword in keywords)) - stopwords
    ranked = []
    replaced = set()
    for document in documents:
        card = cards[document.id]
        title = card.get("title") or re.sub(r"\.pdf$", "", card["file_name"], flags=re.I)
        title_words = _search_words(title)
        title_key = re.sub(r"[^\w]", "", title.casefold())
        abstract = card.get("abstract") or (card.get("indexed_stats") or {}).get("summary") or ""
        base = _arxiv_base(card.get("arxiv_id")) or _arxiv_base(title)
        doi = paper_doi(card.get("doi"))
        matches = [
            (index, row) for index, row in enumerate(external) if (
                base and base == _arxiv_base(row.get("arxiv_id"))
                or doi and doi == paper_doi(row.get("doi"))
                or len(title_key) >= 12 and title_key == re.sub(r"[^\w]", "", row["title"].casefold())
            )
        ]
        match = matches[0][1] if matches else {}
        year = card.get("year") or match.get("year")
        first_submitted = card.get("first_submitted") or match.get("published") or ""
        if type(year) is not int and first_submitted[:4].isdigit():
            year = int(first_submitted[:4])
        if not within_years(year, low, high):
            continue
        score = 2 * len(terms & title_words) + len(terms & _search_words(abstract))
        if not (matches or score or document.id in passages):
            continue
        ranked.append((bool(matches), score, document.id, [index for index, _ in matches], {
            **match, "title": match["title"] if _arxiv_base(title) and match else title,
            "abstract": abstract or match.get("abstract") or passages.get(document.id, ""),
            "authors": card.get("authors") or match.get("authors", []), "year": year,
            "origins": ["Library"], "library_document_id": document.id,
        }))
    local = []
    for _, _, _, indices, item in sorted(ranked, key=lambda row: row[:3], reverse=True)[:CONFIG.ARXIV_SEARCH_LIMIT]:
        if any(index in replaced for index in indices):
            continue
        replaced.update(indices)
        local.append(item)
    return local + [row for index, row in enumerate(external) if index not in replaced]


def _reserve_imports(db, owner_id, candidates):
    """Reuse the owner's version reservations under the caller's user lock."""
    if not candidates:
        return {}
    active = db.scalar(select(func.count()).select_from(PublicationImport).where(
        PublicationImport.owner_id == owner_id, PublicationImport.status.in_(["queued", "acquiring", "retrying", "ingesting"])))
    recent = db.scalar(select(func.count()).select_from(PublicationImport).where(
        PublicationImport.owner_id == owner_id, PublicationImport.created_at > utc_now() - timedelta(hours=1)))
    profile = extraction_profile()
    reservations = {}
    for candidate in candidates:
        imported = db.scalar(select(PublicationImport).where(
            PublicationImport.owner_id == owner_id, PublicationImport.arxiv_id == candidate.arxiv_id))
        if imported is None:
            if active >= CONFIG.INGESTION_MAX_PENDING_PER_USER or recent >= CONFIG.UPLOAD_LIMIT_PER_HOUR:
                raise HTTPException(429, "Too many approved paper imports; wait before importing more")
            imported = PublicationImport(owner_id=owner_id, arxiv_id=candidate.arxiv_id,
                extractor=profile.extractor, ingestion_profile=ingestion_profile(profile))
            db.add(imported)
            active, recent = active + 1, recent + 1
        elif imported.status == "ready" and imported.document_id:
            previous_paper = db.get(Paper, imported.document_id)
            if previous_paper and previous_paper.status == "deleted":
                if previous_paper.deleted_at is not None:
                    raise HTTPException(409, "This paper is in Trash. Restore it or delete it permanently first.")
                if active >= CONFIG.INGESTION_MAX_PENDING_PER_USER:
                    raise HTTPException(429, "Too many papers are waiting to import")
                imported.status, imported.attempts, imported.dispatched_at = "queued", 0, None
                imported.job_id, imported.document_id = None, None
                imported.available_at, imported.approved_at = utc_now(), utc_now()
                imported.extractor, imported.ingestion_profile = profile.extractor, ingestion_profile(profile)
                active += 1
        if imported.paper_metadata is None:
            imported.paper_metadata = _candidate_metadata(candidate)
        db.flush()
        reservations[candidate.id] = imported
    return reservations


def approve_candidates(db, run, selected_ids, *, include_metadata=False):
    """Persist chat selections and authorize only verified arXiv downloads."""
    if not CONFIG.ARXIV_IMPORT_ENABLED and not include_metadata:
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
    if run.status != "awaiting_selection" and not (include_metadata and run.status == "complete"):
        raise HTTPException(409, "This research run is not waiting for paper selection")
    if "candidate_order" in state and not set(ids).issubset(state["candidate_order"]):
        raise HTTPException(404, "A selected discovery result was not found")
    candidates = db.scalars(select(PublicationCandidate).where(PublicationCandidate.run_id == run.id, PublicationCandidate.relevant.is_(True), PublicationCandidate.id.in_(ids))).all()
    if {c.id for c in candidates} != set(ids):
        raise HTTPException(404, "A selected discovery result was not found")
    if not include_metadata and any(not c.arxiv_id for c in candidates):
        raise HTTPException(422, "Automatic import requires a verified arXiv PDF for each selected paper")
    # Serialize quota checks and duplicate versions across simultaneous approvals.
    db.scalar(select(User).where(User.id == run.owner_id).with_for_update())
    eligible = [candidate for candidate in candidates if candidate.arxiv_id
                and not (candidate.discovery_metadata or {}).get("library_document_id")] if CONFIG.ARXIV_IMPORT_ENABLED else []
    imports = _reserve_imports(db, run.owner_id, eligible)
    for candidate in eligible:
        candidate.import_id = imports[candidate.id].id
    if run.status == "complete" and imports:
        run.status, run.message = "importing", "Approved papers are importing"
    state["approved_ids"], state["approved_at"] = ids, utc_now().isoformat()
    run.flow_state = state


def bookmark_candidate(db, run, candidate):
    """Save an owned result and queue any verified PDF independently of the chat."""
    owner_id = run.owner_id
    if (candidate.discovery_metadata or {}).get("library_document_id"):
        raise HTTPException(422, "Bookmark this paper from your Library")
    db.scalar(select(User).where(User.id == owner_id).with_for_update())
    key = _bookmark_key(candidate)
    bookmark = db.scalar(select(PaperBookmark).where(PaperBookmark.owner_id == owner_id, PaperBookmark.source_key == key))
    if bookmark is None:
        bookmark = PaperBookmark(owner_id=owner_id, source_key=key, paper_metadata=_candidate_metadata(candidate))
        db.add(bookmark)
    if candidate.arxiv_id and not bookmark.import_id:
        if candidate.import_id:
            bookmark.import_id = candidate.import_id
        elif CONFIG.ARXIV_IMPORT_ENABLED:
            bookmark.import_id = _reserve_imports(db, owner_id, [candidate])[candidate.id].id
    db.flush()
    return bookmark


def owned_library_card(db, owner_id, paper_id):
    library = library_cards(db, owner_id)
    for rows in library.values():
        for card in rows:
            if card["id"] == paper_id:
                return card
    for card in library["papers"]:
        if card.get("import_id") == paper_id:
            return card
    raise HTTPException(404, "Paper not found")


def bookmark_library_paper(db, owner_id, paper_id):
    """Save an owned library entry without reserving a second import."""
    db.scalar(select(User).where(User.id == owner_id).with_for_update())
    card = owned_library_card(db, owner_id, paper_id)
    if card.get("bookmark_id"):
        return card["bookmark_id"]

    import_id = card.get("import_id")
    if import_id:
        key = f"arxiv:{card['arxiv_id']}"
        metadata = {field: card[field] for field in (
            "arxiv_id", "title", "abstract", "authors", "first_submitted", "updated", "year", "venue", "doi",
            "origins", "citation_count", "citation_source", "importable", "abstract_url", "pdf_url", "open_full_text_url",
        ) if field in card}
    else:
        key = f"document:{card['document_id']}"
        metadata = {}
    bookmark = db.scalar(select(PaperBookmark).where(PaperBookmark.owner_id == owner_id, PaperBookmark.source_key == key))
    if bookmark is None:
        bookmark = PaperBookmark(owner_id=owner_id, source_key=key, paper_metadata=metadata)
        db.add(bookmark)
    if import_id and not bookmark.import_id:
        bookmark.import_id = import_id
    db.flush()
    return bookmark.id


def library_cards(db, owner_id):
    """Return owned PDF cards and saved entries with import status."""
    documents = db.scalars(select(Paper).where(
        Paper.owner_id == owner_id, Paper.collection == CONFIG.QDRANT_COLLECTION, Paper.status != "deleted",
    ).order_by(Paper.created_at.desc())).all()
    bookmarks = db.scalars(select(PaperBookmark).where(PaperBookmark.owner_id == owner_id)
                           .order_by(PaperBookmark.created_at.desc())).all()
    statement = select(PublicationImport, IngestionJob, Paper).where(
        PublicationImport.owner_id == owner_id).order_by(PublicationImport.created_at.desc())
    rows = db.execute(_with_ingestion_progress(statement)).all()
    imports = {row[0].id: row for row in rows}
    bookmark_ids = {bookmark.import_id: bookmark.id for bookmark in bookmarks if bookmark.import_id}
    document_bookmarks = {bookmark.source_key.removeprefix("document:"): bookmark.id for bookmark in bookmarks
                          if bookmark.source_key.startswith("document:")}
    missing_metadata = [imported.id for imported, _, _ in rows if imported.paper_metadata is None]
    legacy_candidates = db.scalars(select(PublicationCandidate).where(PublicationCandidate.import_id.in_(missing_metadata))
                                    .order_by(PublicationCandidate.id)).all() if missing_metadata else []
    legacy = {candidate.import_id: _candidate_metadata(candidate) for candidate in legacy_candidates}
    document_imports, pending = {}, []
    for imported, job, paper in rows:
        if paper and (paper.status == "deleted" or paper.collection != CONFIG.QDRANT_COLLECTION):
            continue
        metadata = imported.paper_metadata or legacy.get(imported.id) or {
            "title": imported.arxiv_id, "arxiv_id": imported.arxiv_id, **paper_urls(imported.arxiv_id),
        }
        card = {**metadata, **_import_progress(imported, job, paper), "bookmark_id": bookmark_ids.get(imported.id)}
        if paper:
            document_imports.setdefault(paper.id, card)
        else:
            pending.append({**card, "id": imported.id})
    owned_cards = {}
    for paper in documents:
        card = {**paper_payload(paper), "document_id": paper.id, **document_imports.get(paper.id, {}),
                **(paper.bibliographic_metadata or {})}
        card["bookmark_id"] = card.get("bookmark_id") or document_bookmarks.get(paper.id)
        owned_cards[paper.id] = card
    cards = pending + list(owned_cards.values())
    saved = []
    for bookmark in bookmarks:
        if bookmark.source_key.startswith("document:"):
            card = owned_cards.get(bookmark.source_key.removeprefix("document:"))
            if card is None:
                continue
        else:
            import_row = imports.get(bookmark.import_id, (None, None, None))
            document = import_row[2]
            if document and document.status == "deleted":
                continue
            card = {**bookmark.paper_metadata, **_import_progress(*import_row)}
            if document and document.id in owned_cards:
                card.update(document.bibliographic_metadata or {})
            card["created_at"] = owned_cards.get(card["document_id"], {}).get("created_at")
        saved.append({**card, "id": bookmark.id, "bookmark_id": bookmark.id, "saved_at": bookmark.created_at.isoformat()})
    return {"papers": cards, "saved": saved}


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
        row = _import_progress(imported, job, paper)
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
