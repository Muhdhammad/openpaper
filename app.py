"""OpenPaper HTTP composition, verified identity and owned application routes."""

import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
from hashlib import sha256
import json
import logging
from pathlib import Path
from requests import RequestException
from typing import Annotated
from uuid import UUID, uuid4
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import delete, inspect, select, text
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from src.core.auth import Principal, current_principal
from src.core.config import CONFIG
from src.providers.llm import agent_configured
from src.conversations import chat_payload, finish_turn, messages_payload, owned_chat, paper_citation_metadata, reserve_turn, scoped_history
from src.retrieval.guardrails import DocumentScopeError, public_sources
from src.retrieval.rag_engine import is_abstract_question
from src.core.database import session_factory as default_session_factory
from src.workers.jobs import aware, ensure_user, job_payload, paper_payload, publish_job, reserve_upload
from src.workers.trash import move_to_trash, purge_paper, restore_paper, trash_contents
from src.core.models import Chat, IngestionJob, Message, Paper, utc_now
from src.agent.service import ResearchService, owned_run, run_payload
from src.core.models import PaperBookmark, ResearchRun, PublicationImport, PublicationCandidate
from src.discovery.publications import approved_scope, bookmark_candidate, bookmark_library_paper, disclose_scope, library_cards, owned_library_card
from src.discovery.paper_search import PaperDiscovery
from src.discovery.metadata import lookup_metadata
from src.workers.acquisition import publish_import

logger = logging.getLogger(__name__)
CHAT_STREAM_TYPE = "application/x-ndjson"


def chat_stream(work):
    """Send live answer deltas while a worker completes and saves the same turn."""
    async def events():
        loop = asyncio.get_running_loop()
        pending = asyncio.Queue()
        connected = True

        def enqueue(event):
            if connected:
                pending.put_nowait(event)

        def publish(event):
            loop.call_soon_threadsafe(enqueue, event)

        def on_delta(text):
            publish({"type": "delta", "stage": "answer", "text": text})

        def on_sources(sources):
            publish({"type": "sources", "sources": sources})

        def run():
            try:
                result = work(on_delta, on_sources)
                publish({"type": "complete", "result": result})
            except HTTPException as exc:
                publish({"type": "error", "message": exc.detail})
            except Exception:
                logger.exception("Chat stream failed")
                publish({"type": "error", "message": "Chat response failed; retry this question"})

        # The worker owns the turn and its DB session even if the browser leaves.
        loop.run_in_executor(None, run)
        try:
            while True:
                event = await pending.get()
                yield json.dumps(jsonable_encoder(event)) + "\n"
                if event["type"] in {"complete", "error"}:
                    return
        finally:
            connected = False

    return StreamingResponse(events(), media_type=CHAT_STREAM_TYPE,
        headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"})


def build_services():
    """Keep model initialization out of route imports and test database setup."""
    from src.indexing.embedding import SparseEmbedding, build_dense_embedding
    from src.retrieval.rag_engine import RAG
    from src.retrieval.retriever import Retriever
    from src.retrieval.vectordb import QdrantVDB

    dense, sparse = build_dense_embedding(), SparseEmbedding()
    index = QdrantVDB(CONFIG.QDRANT_COLLECTION, CONFIG.EMBEDDING_DIMENSION, url=CONFIG.QDRANT_URL, api_key=CONFIG.QDRANT_API_KEY)
    index.create_collection()
    retriever = Retriever(index, dense, sparse)
    rag = RAG(retriever, llm_name=CONFIG.ANSWER_MODEL, provider=CONFIG.ANSWER_PROVIDER, top_k=10, use_hybrid_search=True, reranking=True)
    return {"index": index, "rag": rag}


def get_db(request: Request):
    """Bound one ORM session to a request and roll back uncommitted failures."""
    with request.app.state.session_factory() as db:
        yield db


Db = Annotated[Session, Depends(get_db)]
Identity = Annotated[Principal, Depends(current_principal)]


class QueryRequest(BaseModel):
    """Accept user intent and selections; identity/history are resolved server-side."""

    query: str = Field(min_length=1, max_length=12000)
    top_k: int = Field(default=10, ge=1, le=30)
    document_ids: list[UUID] | None = Field(default=None, max_length=100)
    paper_filter: str | None = Field(default=None, max_length=255)
    chat_id: UUID | None = None
    request_id: UUID = Field(default_factory=uuid4)
    workflow: Literal["auto", "library", "discover"] = "auto"
    start_year: int | None = Field(default=None, ge=1991, le=2100)
    end_year: int | None = Field(default=None, ge=1991, le=2100)
    publication_run_id: UUID | None = None
    publication_ids: list[UUID] | None = Field(default=None, max_length=100)

    @model_validator(mode="after")
    def validate_publication_scope(self):
        """A publication selection must never silently become an unscoped query."""
        if self.publication_ids is not None and self.publication_run_id is None:
            raise ValueError("publication_ids requires publication_run_id")
        return self


class PaperApproval(BaseModel):
    """Approve only persisted candidate IDs, never arbitrary download targets."""

    selected_ids: list[UUID] = Field(min_length=1, max_length=20)
    include_metadata: bool = False


class ChatRequest(BaseModel):
    """Allow a short display title without arbitrary client ownership fields."""

    title: str = Field(default="New chat", min_length=1, max_length=120)


class ChatUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=1, max_length=120)
    starred: bool | None = None


def authorized_papers(db, owner_id: str, query: QueryRequest, *, with_report=False):
    """Snapshot owned ready scope before retrieval; empty selection stays empty."""
    report = None
    if query.publication_run_id:
        papers, report = approved_scope(db, owner_id, query.publication_run_id, query.publication_ids)
    else:
        papers = db.scalars(select(Paper).where(Paper.owner_id == owner_id, Paper.collection == CONFIG.QDRANT_COLLECTION, Paper.status == "ready")).all()
    if query.document_ids is not None:
        selected = {str(value) for value in query.document_ids}
        if not selected.issubset({paper.id for paper in papers}):
            raise HTTPException(404, "A selected ready paper was not found")
        papers = [paper for paper in papers if paper.id in selected]
    if query.paper_filter:
        matches = [paper for paper in papers if paper.file_name == query.paper_filter]
        if not matches:
            raise HTTPException(404, "Selected ready paper not found")
        if len(matches) > 1:
            raise HTTPException(409, "Select this paper by document ID; its filename is ambiguous")
        papers = matches
    if report is not None:
        ids = {paper.id for paper in papers}
        report["included_papers"] = [item for item in report["included_papers"] if item["document_id"] in ids]
    return (papers, report) if with_report else papers


def create_app(*, factory=None, services=None, publisher=None, research=None) -> FastAPI:
    """Compose production services, with explicit dependency seams for offline tests."""

    @asynccontextmanager
    async def lifespan(application):
        application.state.session_factory = factory or default_session_factory()
        if factory is None:
            with application.state.session_factory() as db:
                db.execute(text("SELECT 1"))
                schema = inspect(db.get_bind())
                required = {"users", "chats", "research_runs", "research_tool_calls", "publication_candidates", "publication_imports"}
                if not required.issubset(schema.get_table_names()) or "scholar_id" not in {
                    column["name"] for column in schema.get_columns("publication_candidates")
                } or not {"starred", "title_edited"}.issubset(column["name"] for column in schema.get_columns("chats")) or \
                    not {"bibliographic_metadata", "deleted_at", "trash_previous_status"}.issubset(
                        column["name"] for column in schema.get_columns("documents")
                    ):
                    raise RuntimeError("Apply migrations with python -m src.agent.checkpoints before starting the API")
        application.state.services = services if services is not None else build_services()
        application.state.publish = publisher or publish_job
        application.state.research = research or ResearchService(application.state.session_factory, application.state.services["rag"])
        CONFIG.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        yield
        if services is None:
            application.state.services["index"].client.close()

    application = FastAPI(title="OpenPaper", version="2.0.0", lifespan=lifespan)
    application.add_middleware(CORSMiddleware,
        allow_origins=[origin.strip() for origin in CONFIG.CORS_ORIGINS.split(",") if origin.strip()],
        allow_methods=["GET", "POST", "PATCH", "DELETE"], allow_headers=["Authorization", "Content-Type"],
    )

    @application.get("/health")
    def health(request: Request, db: Db):
        """Report infrastructure availability without returning credentials or paths."""
        try:
            db.execute(text("SELECT 1"))
            request.app.state.services["index"].client.get_collection(CONFIG.QDRANT_COLLECTION)
        except Exception as exc:
            raise HTTPException(503, "Database or vector service unavailable") from exc
        return {"status": "ok", "auth_configured": bool(CONFIG.CLERK_ISSUER)}

    @application.get("/documents")
    def documents(identity: Identity, db: Db):
        """List SQL-owned records; unregistered legacy vectors remain invisible."""
        papers = db.scalars(select(Paper).where(Paper.owner_id == identity.user_id, Paper.collection == CONFIG.QDRANT_COLLECTION, Paper.status != "deleted").order_by(Paper.created_at.desc())).all()
        ready = [paper.file_name for paper in papers if paper.status == "ready"]
        return {"documents": [paper_payload(paper) for paper in papers], "Documents": ready, "Total Documents": len(ready)}

    @application.get("/paper-library")
    def paper_library(identity: Identity, db: Db):
        return library_cards(db, identity.user_id)

    @application.get("/paper-library/{paper_id}")
    def library_paper(paper_id: UUID, identity: Identity, db: Db):
        paper = owned_library_card(db, identity.user_id, str(paper_id))
        if paper["status"] == "ready" and paper.get("document_id") and not paper.get("indexed_stats", {}).get("summary"):
            result = db.scalar(select(IngestionJob.result).join(Paper, Paper.id == IngestionJob.document_id).where(
                IngestionJob.document_id == paper["document_id"], IngestionJob.owner_id == identity.user_id,
                IngestionJob.index_document_id == Paper.index_document_id, IngestionJob.status == "complete",
            ).order_by(IngestionJob.created_at.desc()).limit(1))
            if result and result.get("summary"):
                paper["indexed_stats"] = {**paper.get("indexed_stats", {}), "summary": result["summary"]}
        return paper

    @application.put("/paper-library/{paper_id}/bookmark")
    def save_library_paper(paper_id: UUID, identity: Identity, db: Db):
        bookmark_id = bookmark_library_paper(db, identity.user_id, str(paper_id))
        db.commit()
        return {"id": bookmark_id}

    @application.post("/paper-library/{paper_id}/metadata")
    def fill_library_metadata(paper_id: UUID, identity: Identity, db: Db):
        """Resolve only missing metadata for a ready, owned PDF."""
        owner_id = identity.user_id
        statement = select(Paper).where(Paper.id == str(paper_id), Paper.owner_id == owner_id,
            Paper.collection == CONFIG.QDRANT_COLLECTION, Paper.status != "deleted")
        paper = db.scalar(statement)
        if paper is None:
            raise HTTPException(404, "Paper not found")
        if paper.status != "ready":
            raise HTTPException(409, "Wait until the paper is ready to fill metadata")
        card = owned_library_card(db, owner_id, paper.id)
        index_id = paper.index_document_id
        job = db.scalar(select(IngestionJob).where(IngestionJob.document_id == paper.id,
            IngestionJob.owner_id == owner_id, IngestionJob.index_document_id == index_id,
            IngestionJob.status == "complete").order_by(IngestionJob.created_at.desc()).limit(1))
        pdf_path, artifacts = (job.pdf_path, (job.result or {}).get("artifacts", {})) if job else (None, {})
        db.rollback()  # Do not hold a database transaction open during third-party requests.
        match = lookup_metadata(card, owner_id, pdf_path, artifacts)
        if not match:
            return {"status": "no_match"}

        paper = db.scalar(statement.with_for_update().execution_options(populate_existing=True))
        if paper is None or paper.status != "ready" or paper.index_document_id != index_id:
            raise HTTPException(409, "The paper changed during lookup; try again")
        card = owned_library_card(db, owner_id, paper.id)
        changes = {
            field: value for field, value in match.items()
            if field not in {"citation_source", "metadata_sources"}
            and (card.get(field) in (None, "", []) or field == "title" and card.get("title") == card.get("arxiv_id"))
        }
        if not changes:
            return {"status": "unchanged"}
        if "citation_count" in changes and match.get("citation_source"):
            changes["citation_source"] = match["citation_source"]
        fields = dict(paper.bibliographic_metadata or {})
        fields["metadata_sources"] = list(dict.fromkeys(fields.get("metadata_sources", []) + match.get("metadata_sources", [])))
        paper.bibliographic_metadata = {**fields, **changes}
        db.commit()
        return {"status": "updated"}

    @application.get("/paper-library/{paper_id}/references")
    def paper_references(paper_id: UUID, identity: Identity, db: Db):
        paper = owned_library_card(db, identity.user_id, str(paper_id))
        discovery = PaperDiscovery()
        try:
            return {"references": discovery.references_for(paper.get("arxiv_id"), paper.get("abstract_url"))}
        except (RequestException, ValueError):
            raise HTTPException(502, "Could not load references") from None
        finally:
            discovery.close()

    @application.get("/documents/{document_id}/pdf")
    def document_pdf(document_id: UUID, identity: Identity, db: Db):
        paper = db.scalar(select(Paper).where(
            Paper.id == str(document_id), Paper.owner_id == identity.user_id,
            Paper.collection == CONFIG.QDRANT_COLLECTION, Paper.status != "deleted"))
        if paper is None:
            raise HTTPException(404, "PDF unavailable")
        stored_paths = db.scalars(select(IngestionJob.pdf_path).where(
            IngestionJob.document_id == paper.id, IngestionJob.owner_id == identity.user_id,
        ).order_by(IngestionJob.created_at.desc()))
        root = CONFIG.UPLOAD_DIR.resolve()
        owner_dir = root / sha256(identity.user_id.encode()).hexdigest()[:24]
        for stored_path in stored_paths:
            path = (root / stored_path).resolve()
            if path.is_relative_to(owner_dir) and path.suffix.lower() == ".pdf" and path.is_file():
                return FileResponse(path, media_type="application/pdf", filename=paper.file_name,
                    content_disposition_type="inline", headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})
        raise HTTPException(404, "PDF unavailable")

    @application.put("/research-runs/{run_id}/papers/{paper_id}/bookmark")
    def save_discovery_paper(run_id: UUID, paper_id: UUID, request: Request, identity: Identity, db: Db):
        """Only a persisted, relevant result from this owner's discovery can be saved."""
        run = owned_run(db, identity.user_id, str(run_id))
        paper = db.scalar(select(PublicationCandidate).where(
            PublicationCandidate.id == str(paper_id), PublicationCandidate.run_id == run.id,
            PublicationCandidate.relevant.is_(True)))
        order = run.flow_state.get("candidate_order")
        if run.workflow != "discover" or paper is None or (order is not None and paper.id not in order):
            raise HTTPException(404, "Discovery paper not found")
        bookmark = bookmark_candidate(db, run, paper)
        bookmark_id, import_id = bookmark.id, bookmark.import_id
        db.commit()
        if import_id and CONFIG.ARXIV_IMPORT_ENABLED:
            try:
                request.app.state.research.import_publisher(import_id)
            except Exception:
                logger.warning("Bookmark import %s left in the acquisition outbox", import_id)
        return {"id": bookmark_id, "import_id": import_id}

    @application.post("/research-runs/{run_id}/papers/{paper_id}/dismissal")
    def dismiss_discovery_paper(run_id: UUID, paper_id: UUID, identity: Identity, db: Db):
        """Hide a candidate from this owner's results without changing its approval or bookmark."""
        run = owned_run(db, identity.user_id, str(run_id), lock=True)
        candidate_id = str(paper_id)
        candidate = db.scalar(select(PublicationCandidate.id).where(
            PublicationCandidate.id == candidate_id, PublicationCandidate.run_id == run.id,
            PublicationCandidate.relevant.is_(True)))
        order = run.flow_state.get("candidate_order")
        if run.workflow != "discover" or candidate is None or (order is not None and candidate_id not in order):
            raise HTTPException(404, "Discovery paper not found")
        if run.status in {"queued", "running"}:
            raise HTTPException(409, "Wait for the paper search to finish")
        dismissed = list(dict.fromkeys([*run.flow_state.get("dismissed_candidate_ids", []), candidate_id]))
        run.flow_state = {**run.flow_state, "dismissed_candidate_ids": dismissed}
        db.commit()
        return {"dismissed_ids": dismissed}

    @application.delete("/paper-library/bookmarks/{bookmark_id}")
    def remove_bookmark(bookmark_id: UUID, identity: Identity, db: Db):
        db.execute(delete(PaperBookmark).where(
            PaperBookmark.id == str(bookmark_id), PaperBookmark.owner_id == identity.user_id))
        db.commit()
        return {"message": "Bookmark removed"}

    @application.post("/documents/upload", status_code=202)
    async def upload(request: Request, identity: Identity, db: Db, file: UploadFile = File(...), force: bool = False):
        """Stage a bounded PDF, reserve it durably, and best-effort publish its ID."""
        name = (file.filename or "paper.pdf").replace("\\", "/").rsplit("/", 1)[-1]
        if Path(name).suffix.lower() != ".pdf" or len(name) > 255:
            await file.close()
            raise HTTPException(415, "Upload a PDF with a filename of at most 255 characters")
        folder = CONFIG.UPLOAD_DIR / sha256(identity.user_id.encode()).hexdigest()[:24]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{uuid4()}.pdf"
        digest, count, header, keep_file = sha256(), 0, b"", False
        try:
            with path.open("xb") as output:
                while block := await file.read(1024 * 1024):
                    header = header or block[:5]
                    count += len(block)
                    if count > CONFIG.MAX_UPLOAD_MB * 1024 * 1024:
                        raise HTTPException(413, f"PDF exceeds the {CONFIG.MAX_UPLOAD_MB} MB limit")
                    digest.update(block)
                    output.write(block)
            if header != b"%PDF-":
                raise HTTPException(415, "The uploaded file is not a valid PDF")
            job, paper, created = reserve_upload(db, identity.user_id, digest.hexdigest(), path, name, force)
            keep_file = created
            response = job_payload(job, paper)
            if created:
                try:
                    await run_in_threadpool(request.app.state.publish, job.id)
                except Exception:
                    logger.warning("Job %s committed; dispatcher will recover queue delivery", job.id)
            return response
        finally:
            await file.close()
            if not keep_file:
                path.unlink(missing_ok=True)

    @application.get("/ingestion-jobs")
    def jobs(identity: Identity, db: Db):
        """Recover recent job cards after reload without relying on Redis results."""
        rows = db.execute(select(IngestionJob, Paper).join(Paper, Paper.id == IngestionJob.document_id).where(IngestionJob.owner_id == identity.user_id).order_by(IngestionJob.created_at.desc()).limit(50)).all()
        return {"jobs": [job_payload(job, paper) for job, paper in rows]}

    @application.get("/ingestion-jobs/{job_id}")
    def job_status(job_id: UUID, identity: Identity, db: Db):
        """Treat foreign job IDs exactly like absent IDs."""
        row = db.execute(select(IngestionJob, Paper).join(Paper).where(IngestionJob.id == str(job_id), IngestionJob.owner_id == identity.user_id)).first()
        if row is None:
            raise HTTPException(404, "Ingestion job not found")
        return job_payload(*row)

    @application.delete("/documents/{document_id}")
    def delete_document(document_id: UUID, identity: Identity, db: Db):
        move_to_trash(db, identity.user_id, str(document_id))
        return {"message": "Paper moved to Trash"}

    @application.get("/paper-trash")
    def paper_trash(identity: Identity, db: Db):
        return {"papers": trash_contents(db, identity.user_id)}

    @application.post("/paper-trash/{document_id}/restore")
    def restore_document(document_id: UUID, identity: Identity, db: Db):
        restore_paper(db, identity.user_id, str(document_id))
        return {"message": "Paper restored"}

    @application.delete("/paper-trash/{document_id}")
    def purge_document(document_id: UUID, request: Request, identity: Identity, db: Db):
        purge_paper(db, request.app.state.services["index"], identity.user_id, str(document_id))
        return {"message": "Paper permanently deleted"}

    @application.get("/chats")
    def chats(identity: Identity, db: Db):
        """Load real per-user recent conversations for the sidebar."""
        rows = db.scalars(select(Chat).where(Chat.owner_id == identity.user_id).order_by(Chat.updated_at.desc()).limit(50)).all()
        return {"chats": [chat_payload(chat) for chat in rows]}

    @application.post("/chats", status_code=201)
    def new_chat(payload: ChatRequest, identity: Identity, db: Db):
        """Create a private conversation from the verified session subject."""
        ensure_user(db, identity.user_id)
        record = Chat(owner_id=identity.user_id, title=payload.title)
        db.add(record)
        db.commit()
        return chat_payload(record)

    @application.get("/chats/{chat_id}")
    def chat(chat_id: UUID, identity: Identity, db: Db):
        """Reload saved messages and citations only for the conversation owner."""
        record = owned_chat(db, str(chat_id), identity.user_id)
        return {**chat_payload(record), "messages": messages_payload(db, record.id, record.owner_id)}

    @application.patch("/chats/{chat_id}")
    def update_chat(chat_id: UUID, payload: ChatUpdate, identity: Identity, db: Db):
        """Save display metadata for an owned conversation."""
        record = owned_chat(db, str(chat_id), identity.user_id, lock=True)
        if payload.title is not None:
            title = payload.title.strip()
            if not title:
                raise HTTPException(422, "Chat title cannot be blank")
            record.title = title
            record.title_edited = True
        if payload.starred is not None:
            record.starred = payload.starred
        db.commit()
        return chat_payload(record)

    @application.delete("/chats/{chat_id}")
    def delete_chat(chat_id: UUID, identity: Identity, db: Db):
        """Remove owned messages with their chat, excluding active generation."""
        record = owned_chat(db, str(chat_id), identity.user_id, lock=True)
        if record.pending_request_id and aware(record.pending_until) > utc_now():
            raise HTTPException(409, "Wait for the current answer before deleting this chat")
        request_research = application.state.research
        request_research.delete_chat_runs(db, identity.user_id, record.id)
        db.execute(delete(Message).where(Message.chat_id == record.id))
        db.delete(record)
        db.commit()
        return {"message": "Chat deleted"}

    def answer_query(payload, request, owner_id, db, on_delta=None, on_sources=None):
        """Use trusted ready scope and saved history with the existing answer service."""
        if not payload.query.strip():
            raise HTTPException(422, "Question cannot be blank")
        papers, scope_report = authorized_papers(db, owner_id, payload, with_report=True)
        index_to_public = {paper.index_document_id: paper.id for paper in papers}
        references = paper_citation_metadata(db, papers, include_abstracts=is_abstract_question(payload.query))
        chat_id, history, cached = reserve_turn(db, owner_id, str(payload.chat_id) if payload.chat_id else None,
            str(payload.request_id), payload.query, replay_document_ids=index_to_public)
        if cached:
            return cached

        try:
            options = {"paper_references": {index_id: references[public_id] for index_id, public_id in index_to_public.items()},
                       "compare_selected": payload.document_ids is not None or bool(payload.publication_run_id)}
            if on_delta is not None and on_sources is not None:
                sources_checked = False

                def send_sources(sources):
                    nonlocal sources_checked
                    verified = public_sources(sources, index_to_public, references)
                    sources_checked = bool(verified)
                    on_sources(verified)

                def send_delta(text):
                    if not sources_checked:
                        raise DocumentScopeError("Answer stream arrived before authorized sources")
                    on_delta(text)

                options.update(on_delta=send_delta, on_sources=send_sources)
            result = request.app.state.services["rag"].generate_response(
                query=payload.query, top_k=payload.top_k,
                document_ids=list(index_to_public), chat_history=scoped_history(history, index_to_public), **options,
            )
            result["sources"] = public_sources(result["sources"], index_to_public, references)
            if scope_report is not None:
                result = disclose_scope(result, scope_report)
            finish_turn(db, owner_id, chat_id, str(payload.request_id), result, document_ids=index_to_public)
            return {**result, "chat_id": chat_id}
        except HTTPException:
            raise
        except Exception as exc:
            db.rollback()
            finish_turn(db, owner_id, chat_id, str(payload.request_id), None)
            from src.retrieval.retriever import RetrievalError

            if isinstance(exc, RetrievalError):
                logger.warning("Answer generation failed for chat %s. %s", chat_id, exc)
            else:
                logger.exception("Answer generation failed for chat %s", chat_id)
            raise HTTPException(502, "Answer generation failed; retry this question") from exc

    @application.post("/query")
    def query(payload: QueryRequest, request: Request, identity: Identity):
        def answer(on_delta=None, on_sources=None):
            with request.app.state.session_factory() as db:
                return answer_query(payload, request, identity.user_id, db, on_delta, on_sources)

        if CHAT_STREAM_TYPE in request.headers.get("accept", ""):
            return chat_stream(answer)
        return answer()

    @application.get("/research-runs/config")
    def research_config(identity: Identity):
        """Advertise Research mode only when explicitly enabled and configured."""
        return {"enabled": agent_configured(), "discovery_enabled": bool(agent_configured() and CONFIG.ARXIV_DISCOVERY_ENABLED),
                "imports_enabled": CONFIG.ARXIV_IMPORT_ENABLED, "import_limit": CONFIG.ARXIV_IMPORT_LIMIT,
                "evidence_refinement_enabled": CONFIG.EVIDENCE_REFINEMENT_ENABLED}

    @application.post("/research-runs", status_code=202)
    def create_research(payload: QueryRequest, request: Request, identity: Identity, db: Db):
        """Reserve a private graph thread; execution is a separate resumable call."""
        if not payload.query.strip():
            raise HTTPException(422, "Question cannot be blank")
        papers = authorized_papers(db, identity.user_id, payload)
        return request.app.state.research.create(identity.user_id, payload, papers)

    @application.get("/research-runs")
    def research_runs(identity: Identity, db: Db, chat_id: UUID | None = None):
        """Recover recent runs, optionally for an owned conversation after reload."""
        statement = select(ResearchRun).where(ResearchRun.owner_id == identity.user_id)
        if chat_id:
            owned_chat(db, str(chat_id), identity.user_id)
            statement = statement.where(ResearchRun.chat_id == str(chat_id))
        records = db.scalars(statement.order_by(ResearchRun.created_at.desc()).limit(20)).all()
        return {"runs": [run_payload(db, record) for record in records]}

    @application.get("/research-runs/{run_id}")
    def research_status(run_id: UUID, identity: Identity, db: Db):
        """Return owned action status without exposing native model/checkpoint data."""
        return run_payload(db, owned_run(db, identity.user_id, str(run_id)))

    @application.post("/research-runs/{run_id}/resume")
    def resume_research(run_id: UUID, request: Request, identity: Identity):
        """Revalidate identity and scope before starting or continuing graph work."""
        return request.app.state.research.advance(identity.user_id, str(run_id))

    @application.post("/research-runs/{run_id}/cancel")
    def cancel_research(run_id: UUID, request: Request, identity: Identity):
        """Request cooperative cancellation without waiting for the model call."""
        return request.app.state.research.cancel(identity.user_id, str(run_id))

    @application.post("/research-runs/{run_id}/approve")
    def approve_research(run_id: UUID, payload: PaperApproval, request: Request, identity: Identity):
        """Record selection/consent, then resume only this owned selection interrupt."""
        return request.app.state.research.approve(identity.user_id, str(run_id), [str(value) for value in payload.selected_ids],
                                                  include_metadata=payload.include_metadata)

    @application.post("/publication-imports/{import_id}/retry")
    def retry_import(import_id: UUID, identity: Identity, db: Db):
        """Explicitly retry a failed approved version without approving new papers."""
        if not CONFIG.ARXIV_IMPORT_ENABLED:
            raise HTTPException(503, "arXiv imports are disabled")
        imported = db.scalar(select(PublicationImport).where(PublicationImport.id == str(import_id), PublicationImport.owner_id == identity.user_id).with_for_update())
        if imported is None:
            raise HTTPException(404, "Paper import not found")
        if imported.status != "failed":
            raise HTTPException(409, "Only a failed paper import can be retried")
        if aware(imported.updated_at) > utc_now() - timedelta(seconds=30):
            raise HTTPException(429, "Wait briefly before retrying this import")
        from src.processing.extraction import extraction_profile, ingestion_profile
        profile = extraction_profile()
        imported.extractor, imported.ingestion_profile = profile.extractor, ingestion_profile(profile)
        imported.status, imported.attempts, imported.dispatched_at = "queued", 0, None
        imported.job_id, imported.document_id = None, None
        imported.available_at, imported.message = utc_now(), "Retry approved; waiting to acquire paper"
        parents = db.scalars(select(ResearchRun).join(PublicationCandidate, PublicationCandidate.run_id == ResearchRun.id).where(
            PublicationCandidate.import_id == imported.id, ResearchRun.owner_id == identity.user_id, ResearchRun.status.in_(["complete", "failed"]))).all()
        for parent in parents:
            parent.status, parent.message = "importing", "Retrying approved paper imports"
        db.commit()
        try:
            publish_import(imported.id)
        except Exception:
            pass  # The acquisition outbox remains recoverable.
        return {"id": imported.id, "status": imported.status}

    return application


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8003)
