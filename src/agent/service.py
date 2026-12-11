"""Owned research runs, replay-safe read tools and bounded graph execution."""

from datetime import timedelta
import logging
from time import perf_counter
import re
import json
from langgraph.types import Command

from fastapi import HTTPException
from pydantic import ValidationError
from sqlalchemy import delete, select

from src.agent.checkpoints import postgres_checkpointer
from src.agent.contracts import TOOLS, DISCOVERY_TOOLS, PAPER_TOOLS
from src.agent.workflows import PublicationWorkflow
from src.agent.graph import build_graph
from src.agent.errors import StopResearch
from src.core.config import CONFIG
from src.conversations import finish_turn, paper_citation_metadata, reserve_turn, scoped_history
from src.retrieval.guardrails import public_sources
from src.retrieval.rag_engine import is_abstract_question, is_comparison_question
from src.core.database import advisory_lock
from src.providers.llm import agent_configured, controller as configured_controller, provider_error_message
from src.workers.jobs import aware
from src.core.models import Chat, Message, Paper, PublicationCandidate, ResearchRun, ResearchToolCall, new_id, utc_now
from src.discovery.arxiv import ArxivClient, search_query, year_filters
from src.discovery.paper_search import PaperDiscovery, DiscoveryResult
from src.discovery.publications import approved_scope, approve_candidates, candidate_payloads, library_discovery, store_candidates, disclose_scope
from src.workers.acquisition import publish_import

logger = logging.getLogger(__name__)
TERMINAL = {"complete", "failed", "cancelled", "stopped"}


def owned_run(db, owner_id: str, run_id: str, *, lock=False):
    """Resolve threads through application ownership, never raw graph endpoints."""
    statement = select(ResearchRun).where(ResearchRun.id == run_id, ResearchRun.owner_id == owner_id)
    run = db.scalar(statement.with_for_update() if lock else statement)
    if run is None:
        raise HTTPException(404, "Research run not found")
    return run


def run_payload(db, run: ResearchRun):
    """Expose bounded action status and the final answer without internal prompts."""
    actions = db.scalars(select(ResearchToolCall).where(ResearchToolCall.run_id == run.id).order_by(ResearchToolCall.created_at)).all()
    papers = db.scalars(select(PublicationCandidate).where(PublicationCandidate.run_id == run.id, PublicationCandidate.relevant.is_(True))).all() if run.workflow == "discover" else []
    order = run.flow_state.get("candidate_order")
    if order is not None:
        by_id = {p.id: p for p in papers}
        papers = [by_id[key] for key in order if key in by_id]
    return {"id": run.id, "chat_id": run.chat_id, "request_id": run.request_id, "status": run.status, "workflow": run.workflow, "question": run.question,
            "message": run.message, "cancel_requested": run.cancel_requested,
            "model_calls": run.model_calls, "tool_calls": run.tool_calls,
            "elapsed_ms": run.elapsed_ms, "deadline": run.deadline.isoformat(),
            "result": run.result if run.status == "complete" else None,
            "papers": candidate_payloads(db, run.owner_id, papers), "filters": run.flow_state.get("filters"),
            "selection_ids": run.flow_state.get("approved_ids", []),
            "dismissed_ids": run.flow_state.get("dismissed_candidate_ids", []),
            "publication_run_id": run.id if run.workflow == "discover" else run.flow_state.get("publication_run_id"),
            "scope": run.flow_state.get("scope_report", {}), "discovery_gaps": run.flow_state.get("discovery_gaps", []),
            "ranked_paper_count": len(order) if order is not None else None,
            "actions": [{"id": a.call_id, "name": a.name, "status": a.status, "elapsed_ms": a.elapsed_ms,
                         "search_activity": (a.output or {}).get("search_activity", [])} for a in actions]}


class ResearchService(PublicationWorkflow):
    """Coordinate one graph per research request without another job framework."""

    lookup = staticmethod(owned_run)

    def __init__(self, factory, rag, *, controller=None, checkpoints=postgres_checkpointer, lock=advisory_lock, source=None, import_publisher=publish_import):
        """Inject provider/saver seams for tests; production always uses PostgreSQL."""
        self.factory, self.rag = factory, rag
        self.controller = controller or configured_controller()
        self.checkpoints, self.lock = checkpoints, lock
        self.source, self.import_publisher = source, import_publisher

    def require_enabled(self):
        """Fail closed until the operator has configured and enabled Research mode."""
        if not agent_configured():
            raise HTTPException(503, "Research mode is disabled or its selected provider is not configured")

    def create(self, owner_id: str, payload, papers):
        """Reserve the chat and owned run atomically; replay identical submissions."""
        self.require_enabled()
        request = payload.model_dump(mode="json")
        workflow = getattr(payload, "workflow", "auto")
        if workflow == "auto":
            discovery_request = re.search(r"\b(find|search|discover|look for|recommend|show me|list)\b.*\b(papers?|articles?|publications?|studies)\b", payload.query, re.I | re.S)
            local_request = re.search(r"\b(my|uploaded|attached|selected|these|library)\b", payload.query, re.I)
            workflow = "discover" if discovery_request and not local_request and payload.document_ids is None and not payload.publication_run_id else "library"
        if workflow == "discover" and not CONFIG.ARXIV_DISCOVERY_ENABLED:
            raise HTTPException(503, "Paper discovery is disabled")
        state = {"evidence_check": bool(CONFIG.EVIDENCE_REFINEMENT_ENABLED), "agent_provider": CONFIG.AGENT_PROVIDER,
                 "scoped_history": True}
        if workflow == "discover":
            try:
                state["filters"] = year_filters(payload.query, getattr(payload, "start_year", None), getattr(payload, "end_year", None))
                state["filters"]["date_basis"] = "publication_year"
                state["search_tool"] = "search_papers"
                count = re.search(r"\b(?:top|find|show|recommend)\s+(?:me\s+)?(\d{1,3})\s+(?:[\w-]+\s+){0,3}(?:papers|articles)\b", payload.query, re.I)
                state["result_limit"] = min(max(1, int(count[1])), 20) if count else CONFIG.ARXIV_SEARCH_LIMIT
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
        with self.factory() as db:
            previous = db.scalar(select(ResearchRun).where(ResearchRun.owner_id == owner_id, ResearchRun.request_id == str(payload.request_id)))
            if previous:
                if previous.request_payload != request:
                    raise HTTPException(409, "This research request ID already has different inputs")
                return run_payload(db, previous)
            chat_id, history, cached = reserve_turn(db, owner_id, str(payload.chat_id) if payload.chat_id else None, str(payload.request_id), payload.query, commit=False)
            if cached:
                raise HTTPException(409, "Use a new request ID for research")
            # The owner row lock in reserve_turn serializes concurrent submissions.
            previous = db.scalar(select(ResearchRun).where(ResearchRun.owner_id == owner_id, ResearchRun.request_id == str(payload.request_id)))
            if previous:
                db.rollback()
                if previous.request_payload != request:
                    raise HTTPException(409, "This research request ID already has different inputs")
                return run_payload(db, previous)
            run = ResearchRun(id=new_id(), owner_id=owner_id, chat_id=chat_id,
                request_id=str(payload.request_id), request_payload=request, question=payload.query,
                workflow=workflow, flow_state=state,
                document_scope={} if workflow == "discover" else {p.id: p.index_document_id for p in papers}, history=history,
                model=CONFIG.AGENT_MODEL, model_limit=CONFIG.AGENT_MAX_MODEL_CALLS,
                tool_limit=CONFIG.AGENT_MAX_TOOL_CALLS,
                deadline=utc_now() + timedelta(seconds=CONFIG.AGENT_TIMEOUT_SECONDS))
            if getattr(payload, "publication_run_id", None):
                if workflow != "library":
                    raise HTTPException(422, "An approved paper selection is a library-question scope")
                papers, report = approved_scope(db, owner_id, payload.publication_run_id, payload.publication_ids)
                if payload.document_ids is not None:
                    selected = {str(value) for value in payload.document_ids}
                    if not selected.issubset({paper.id for paper in papers}):
                        raise HTTPException(404, "A selected ready paper was not found")
                    papers = [p for p in papers if p.id in selected]
                run.document_scope = {p.id: p.index_document_id for p in papers}
                run.flow_state = {**state, "publication_run_id": str(payload.publication_run_id), "publication_ids": [str(v) for v in payload.publication_ids] if payload.publication_ids is not None else None,
                    "scope_report": report, "needs_ready": not papers and any(item["status"] not in {"failed", "deleted", "unavailable"} for item in report["excluded_papers"])}
            db.add(run)
            chat = db.get(Chat, chat_id)
            chat.pending_until = max(aware(chat.pending_until), run.deadline + timedelta(seconds=5))
            db.commit()
            return run_payload(db, run)

    def guard(self, owner_id: str, run_id: str):
        """Revalidate cancellation, deadline, chat reservation and exact ready scope."""
        with self.factory() as db:
            run = owned_run(db, owner_id, run_id)
            if run.cancel_requested:
                raise StopResearch("Research cancelled", "cancelled")
            if utc_now() >= aware(run.deadline):
                raise StopResearch("Research time limit reached; ask a narrower question")
            if run.status in TERMINAL:
                raise StopResearch(run.message, run.status)
            chat = db.get(Chat, run.chat_id)
            released = run.flow_state.get("turn_saved") or run.flow_state.get("paused_turn")
            if chat is None or chat.owner_id != owner_id or not released and chat.pending_request_id != run.request_id:
                raise StopResearch("This research turn was superseded; start a new question", "failed")
            papers = db.scalars(select(Paper).where(Paper.id.in_(list(run.document_scope)), Paper.owner_id == owner_id,
                Paper.status == "ready", Paper.collection == CONFIG.QDRANT_COLLECTION)).all() if run.document_scope else []
            if {p.id: p.index_document_id for p in papers} != run.document_scope:
                raise StopResearch("Selected papers changed or are no longer ready; start a new question", "failed")
            return run, papers

    def model_step(self, owner_id: str, run_id: str, state):
        """Preserve native parts and count model calls durably before execution."""
        run, _ = self.guard(owner_id, run_id)
        if not run.document_scope and run.workflow != "discover":
            return {"result": {"answer": "No ready papers are available in the selected library.", "sources": []}}
        with self.factory.begin() as db:
            record = owned_run(db, owner_id, run_id, lock=True)
            if record.model_calls >= record.model_limit:
                raise StopResearch("Research model-call limit reached")
            record.model_calls += 1
            turn = record.model_calls
            record.message = "Choosing the next library action"
        options = {}
        if run.workflow == "discover":
            name = run.flow_state.get("search_tool", "search_arxiv")
            options = {"tools": PAPER_TOOLS if name == "search_papers" else DISCOVERY_TOOLS,
                       "instructions": f" Discover papers using {name} even when the library is empty. Generate concise search phrases. The server enforces these date filters: {run.flow_state['filters']}"}
        elif run.flow_state.get("evidence_check"):
            brief = [{"id": paper.id, "file_name": paper.file_name} for paper in self.guard(owner_id, run_id)[1][:20]]
            options["instructions"] = " Server-selected ready scope (first 20 metadata entries): " + json.dumps(brief) + ". For a content question, prefer ask_library immediately; omit document_ids to use the authorized scope. There is no need to inspect the library first unless metadata is needed to resolve the user's selection."
        if run.workflow == "library" and len(run.document_scope) > 1 and is_comparison_question(run.question):
            options["instructions"] = options.get("instructions", "") + (
                " For comparisons among the selected papers, ask_library can gather evidence from each. "
                "Omit document_ids unless the user asks to compare a specific subset."
            )
        content = self.controller.decide(state["messages"], run.model, timeout=self.remaining(run), **options)
        self.guard(owner_id, run_id)
        pending = []
        for index, part in enumerate(content.get("parts", [])):
            call = part.get("function_call")
            if call:
                name, arguments = call.get("name", ""), call.get("args", {})
                if not isinstance(name, str) or len(name) > 80 or not isinstance(arguments, dict):
                    raise StopResearch("The model returned an invalid tool request", "failed")
                key = call.get("id") or f"turn-{turn}-part-{index}"
                if not isinstance(key, str) or len(key) > 160:
                    raise StopResearch("The model returned an invalid tool identifier", "failed")
                pending.append({"id": key, "provider_id": call.get("id"), "name": name, "arguments": arguments})
        if not pending:
            # Metadata-only replies are rendered from a committed tool result;
            # arbitrary model prose cannot become an ungrounded research answer.
            with self.factory() as db:
                inspection = db.scalar(select(ResearchToolCall).where(ResearchToolCall.run_id == run_id,
                    ResearchToolCall.name == "inspect_library", ResearchToolCall.status == "complete").order_by(ResearchToolCall.created_at.desc()))
                if inspection:
                    rows = inspection.output["papers"]
                    answer = "Ready papers in this selection:\n" + "\n".join(f"- {p['file_name']} ({p['chunks']} chunks)" for p in rows) if rows else "No ready papers matched that library filter."
                    return {"result": {"answer": answer, "sources": []}}
            raise StopResearch("The model did not request a library tool; try Quick answer", "failed")
        return {"messages": state["messages"] + [content], "pending": pending, "responses": []}

    def tool_step(self, owner_id: str, run_id: str, state):
        """Execute one allowlisted read tool and correlate its durable response."""
        run, papers = self.guard(owner_id, run_id)
        call = state["pending"][0]
        output = self.execute_tool(owner_id, run, papers, call)
        self.guard(owner_id, run_id)
        response = {"name": call["name"], "response": output}
        if call["provider_id"]:
            response["id"] = call["provider_id"]
        parts = state.get("responses", []) + [{"function_response": response}]
        pending = state["pending"][1:]
        with self.factory() as db:
            action_count = owned_run(db, owner_id, run_id).tool_calls
        update = {"pending": pending, "responses": parts, "action_count": action_count}
        if call["name"] == "ask_library" and "answer" in output:
            update["candidate_result" if run.flow_state.get("evidence_check") else "result"] = output
            update["pending"] = []
        if call["name"] in {"search_arxiv", "search_papers"} and "papers" in output:
            update["discovery_result"], update["discovery_pass"], update["pending"] = output, 1, []
        if not update["pending"] or "result" in update:
            update["messages"] = state["messages"] + [{"role": "user", "parts": parts}]
            update["responses"] = []
        if output.get("terminal_error"):
            raise StopResearch(output["error"], "failed")
        return update

    def execute_tool(self, owner_id: str, run: ResearchRun, papers, call):
        """Cache committed tool outputs so graph replay cannot repeat completed RAG."""
        with self.factory.begin() as db:
            previous = db.scalar(select(ResearchToolCall).where(ResearchToolCall.run_id == run.id, ResearchToolCall.call_id == call["id"]))
            if previous:
                if previous.name != call["name"] or previous.arguments != call["arguments"]:
                    raise StopResearch("A tool call ID was reused with different arguments", "failed")
                if previous.status != "running" and previous.output is not None:
                    return previous.output
                # An interrupted, uncommitted provider call may already have
                # incurred a charge. Do not automatically issue it a second time.
                raise StopResearch("A tool call was interrupted before its result was saved; start a new question", "failed")
            current = owned_run(db, owner_id, run.id, lock=True)
            if current.tool_calls >= current.tool_limit:
                raise StopResearch("Research action limit reached")
            current.tool_calls += 1
            current.message = {"inspect_library": "Inspecting selected paper metadata",
                               "search_papers": "Searching the Library and scholarly sources",
                               "search_arxiv": "Searching arXiv"}.get(call["name"], "Reading selected papers")
            record = ResearchToolCall(run_id=run.id, call_id=call["id"], name=call["name"], arguments=call["arguments"])
            db.add(record)
            db.flush()
            record_id = record.id
        started = perf_counter()

        def publish_search_activity(steps):
            # Polls can read provider progress while the tool is running. Only the
            # final status makes the recorded output eligible for graph replay.
            with self.factory.begin() as db:
                record = db.get(ResearchToolCall, record_id)
                record.output = {"search_activity": steps}

        try:
            registry = TOOLS
            if run.workflow == "discover":
                registry = PAPER_TOOLS if run.flow_state.get("search_tool") == "search_papers" else DISCOVERY_TOOLS
            if call["name"] not in registry:
                output = {"error": "Unknown tool. Available tools: " + ", ".join(registry)}
            else:
                arguments = registry[call["name"]][0].model_validate(call["arguments"])
                if call["name"] in {"search_arxiv", "search_papers"}:
                    if not CONFIG.ARXIV_DISCOVERY_ENABLED:
                        raise StopResearch("arXiv discovery is disabled", "failed")
                    multi = call["name"] == "search_papers"
                    transport = self.source or (PaperDiscovery() if multi else ArxivClient())
                    filters = run.flow_state["filters"]
                    try:
                        options = {"directions": arguments.directions, "seed_title": arguments.seed_title} if multi else {}
                        if isinstance(transport, PaperDiscovery):
                            options.update(on_activity=publish_search_activity, include_google_scholar=call["id"] != "discovery-refinement")
                        if multi:
                            response = transport.search(arguments.keywords, filters, **options)
                            found = response if isinstance(response, DiscoveryResult) else DiscoveryResult(papers=response)
                        else:
                            found = DiscoveryResult(on_activity=publish_search_activity)
                            query = search_query(arguments.keywords, filters)
                            found.report("arXiv", "running", query=query)
                            found.papers = transport.search(arguments.keywords, filters)
                            found.report("arXiv", "complete", query=query, count=len(found.papers))
                    finally:
                        if self.source is None:
                            transport.close()
                    library_query = "\n".join(arguments.keywords)
                    if multi:
                        found.report("Library", "running", query=library_query)
                    with self.factory.begin() as db:
                        candidates = library_discovery(
                            db, owner_id, arguments.keywords, filters, found.papers,
                            getattr(self.rag, "retriever", None),
                        ) if multi else found.papers
                        rows = store_candidates(db, run.id, candidates)
                        output = {"papers": [{"id": c.id, "arxiv_id": c.arxiv_id, "title": c.title, "abstract": c.abstract[:1600],
                            "first_submitted": c.published.isoformat() if c.published else None,
                            **{key: value for key, value in (c.discovery_metadata or {}).items()
                               if key not in {"library_document_id", "oa_pdf_url", "oa_landing_url"}}} for c in rows],
                            "filters": filters, "source_gaps": found.gaps}
                    if multi:
                        found.report("Library", "complete", query=library_query,
                                     count=sum(bool(paper.get("library_document_id")) for paper in candidates))
                    output["search_activity"] = found.activity
                elif call["name"] == "inspect_library":
                    matches = sorted((p for p in papers if arguments.title_contains.casefold() in p.file_name.casefold()), key=lambda p: p.created_at, reverse=True)
                    output = {"papers": [{"id": p.id, "file_name": p.file_name, "chunks": p.expected_chunks, "uploaded_at": p.created_at.isoformat()} for p in matches[:arguments.limit]],
                              "total_matches": len(matches), "truncated": len(matches) > arguments.limit}
                else:
                    selected = {str(value) for value in arguments.document_ids} if arguments.document_ids is not None else set(run.document_scope)
                    if not arguments.question.strip():
                        raise ValueError("Question is blank")
                    if not selected.issubset(run.document_scope):
                        output = {"error": "Requested paper IDs are outside this run's selected ready scope."}
                    else:
                        request = run.request_payload or {}
                        compare_selected = request.get("document_ids") is not None or bool(request.get("publication_run_id"))
                        preserve_question = is_abstract_question(run.question) or (compare_selected and is_comparison_question(run.question))
                        question = run.question if preserve_question else arguments.question
                        include_evidence = bool(run.flow_state.get("evidence_check"))
                        with self.factory() as db:
                            references = paper_citation_metadata(db, [paper for paper in papers if paper.id in selected],
                                                                 include_abstracts=is_abstract_question(question))
                        generation_ids = [run.document_scope[key] for key in sorted(selected)]
                        mapping = {value: key for key, value in run.document_scope.items() if key in selected}
                        result = self.rag.generate_response(query=question, top_k=arguments.top_k,
                            document_ids=generation_ids, chat_history=scoped_history(run.history, generation_ids),
                            include_evidence=include_evidence, compare_selected=compare_selected,
                            paper_references={index_id: references[paper_id] for index_id, paper_id in mapping.items()})
                        output = self.map_result(result, mapping, evidence=include_evidence, references=references)
        except (ValidationError, ValueError):
            output = {"error": "Invalid tool arguments or result. Respect the declared schema and selected paper IDs."}
        except Exception as exc:
            output = {"error": provider_error_message(exc), "terminal_error": True}
            logger.warning("Research tool failed run=%s tool=%s error_type=%s", run.id, call["name"], type(exc).__name__)
        with self.factory.begin() as db:
            record = db.get(ResearchToolCall, record_id)
            if record.output and "search_activity" in record.output:
                output.setdefault("search_activity", record.output["search_activity"])
            record.output = output
            record.status = "failed" if "error" in output else "complete"
            record.elapsed_ms = int((perf_counter() - started) * 1000)
        return output

    @staticmethod
    def map_result(result, mapping, *, evidence=False, references=None):
        """Map sources and private evidence to public IDs only after scope checks."""
        output = {"answer": result["answer"], "sources": public_sources(result.get("sources", []), mapping, references)}
        if evidence:
            entries = result.get("evidence", [])
            mapped = public_sources([item["source"] for item in entries], mapping, references)
            output["evidence"] = [{"source": source, "text": item.get("text", "")} for source, item in zip(mapped, entries)]
        return output

    def pause(self, owner_id, run_id, kind, elapsed_ms):
        """Save a human/ready-paper wait without keeping the chat or request busy."""
        with self.factory() as db:
            run = owned_run(db, owner_id, run_id, lock=True)
            run.elapsed_ms += elapsed_ms
            state = dict(run.flow_state)
            if kind == "paper_selection":
                run.status, run.message = "awaiting_selection", "Choose which papers to show in chat"
                if not state.get("turn_saved"):
                    state["turn_saved"] = True
                    run.flow_state = state
                    finish_turn(db, owner_id, run.chat_id, run.request_id, {"answer": "Review the papers I found and choose which ones to show here.", "sources": []})
            else:
                run.status, run.message = "waiting_papers", "Selected papers are still processing; resume when papers are ready"
                state["paused_turn"] = True
                run.flow_state = state
                chat = db.get(Chat, run.chat_id)
                if chat.pending_request_id == run.request_id:
                    chat.pending_request_id, chat.pending_until = None, None
            db.commit()
            return run_payload(db, run)

    def approve(self, owner_id, run_id, selected_ids, *, include_metadata=False):
        """Persist an explicit owned selection before resuming its saved interrupt."""
        self.require_enabled()
        with self.lock(f"openpaper:research:{run_id}", wait=False) as acquired:
            if not acquired:
                raise HTTPException(409, "This research run is already executing")
            with self.factory() as db:
                run = owned_run(db, owner_id, run_id, lock=True)
                if run.workflow != "discover":
                    raise HTTPException(404, "Discovery run not found")
                already_complete = run.status == "complete"
                approve_candidates(db, run, selected_ids, include_metadata=include_metadata)
                db.commit()
                if already_complete:
                    return run_payload(db, run)
        return self.advance(owner_id, run_id)

    def finish(self, owner_id: str, run_id: str, status: str, message: str, result=None, elapsed_ms=0):
        """Commit chat output and terminal run state together, with cancellation winning."""
        with self.factory() as db:
            run = owned_run(db, owner_id, run_id, lock=True)
            if run.status in TERMINAL:
                return run_payload(db, run)
            if run.cancel_requested:
                status, message, result = "cancelled", "Research cancelled", None
            chat = db.get(Chat, run.chat_id)
            if result is not None and run.workflow == "library":
                result = disclose_scope(result, run.flow_state.get("scope_report"))
            run.status, run.message, run.result = status, message, result
            run.elapsed_ms += elapsed_ms
            if run.flow_state.get("turn_saved") or run.flow_state.get("paused_turn"):
                if run.flow_state.get("paused_turn"):
                    message_row = db.scalar(select(Message).where(Message.chat_id == run.chat_id, Message.request_id == run.request_id, Message.role == "user"))
                    if message_row:
                        message_row.status = "failed"
                db.commit()
            elif chat is not None and chat.pending_request_id == run.request_id:
                finish_turn(db, owner_id, run.chat_id, run.request_id, result if status == "complete" else None,
                            document_ids=run.document_scope.values() if run.workflow == "library" else None)
            else:
                run.status, run.message, run.result = "failed", "This research turn was superseded", None
                db.commit()
            return run_payload(db, run)

    def advance(self, owner_id: str, run_id: str):
        """Run/resume a saved thread under one process-independent invocation lock."""
        self.require_enabled()
        with self.factory() as db:
            run = owned_run(db, owner_id, run_id)
            if run.status in TERMINAL:
                return run_payload(db, run)
        with self.lock(f"openpaper:research:{run_id}", wait=False) as acquired:
            if not acquired:
                raise HTTPException(409, "This research run is already executing")
            started = perf_counter()
            try:
                with self.factory() as db:
                    waiting = owned_run(db, owner_id, run_id)
                    if waiting.status == "importing":
                        return run_payload(db, waiting)
                    if waiting.status == "awaiting_selection" and not waiting.flow_state.get("approved_ids"):
                        return run_payload(db, waiting)
                    if waiting.status == "waiting_papers":
                        papers, report = approved_scope(db, owner_id, waiting.flow_state["publication_run_id"], waiting.flow_state.get("publication_ids"))
                        if not papers:
                            waiting.flow_state = {**waiting.flow_state, "scope_report": report}
                            if report["excluded_papers"] and all(item["status"] in {"failed", "deleted", "unavailable"} for item in report["excluded_papers"]):
                                waiting.message = "Selected imports failed or are unavailable; retry failed imports or cancel this question"
                            db.commit()
                            return run_payload(db, waiting)
                        reserve_turn(db, owner_id, waiting.chat_id, waiting.request_id, waiting.question, commit=False)
                        waiting.document_scope = {p.id: p.index_document_id for p in papers}
                        waiting.flow_state = {**waiting.flow_state, "scope_report": report, "paused_turn": False}
                    if waiting.status in {"awaiting_selection", "waiting_papers"}:
                        waiting.deadline = utc_now() + timedelta(seconds=CONFIG.AGENT_TIMEOUT_SECONDS)
                    db.commit()
                run, _ = self.guard(owner_id, run_id)
                if run.model != CONFIG.AGENT_MODEL or run.flow_state.get("agent_provider", "GEMINI") != CONFIG.AGENT_PROVIDER:
                    raise StopResearch("Agent provider or model changed; start a new research question", "failed")
                with self.factory.begin() as db:
                    owned_run(db, owner_id, run_id).status = "running"
                with self.checkpoints() as saver:
                    graph = build_graph(self, owner_id, run_id, saver)
                    config = {"configurable": {"thread_id": run_id}, "recursion_limit": 2 * (run.model_limit + run.tool_limit) + 20}
                    saved = graph.get_state(config)
                    initial = None
                    if saved.values and run.workflow == "library" and not run.flow_state.get("scoped_history"):
                        raise StopResearch("Start a new question to apply the current paper scope to chat history", "failed")
                    if not saved.values:
                        context = [{"role": "model" if msg["role"] == "assistant" else "user", "parts": [{"text": msg["content"]}]}
                                   for msg in scoped_history(run.history, run.document_scope.values())]
                        initial = {"run_id": run_id, "document_ids": list(run.document_scope), "deadline": run.deadline.isoformat(),
                            "messages": context + [{"role": "user", "parts": [{"text": run.question}]}], "pending": [], "responses": [], "action_count": 0, "await_ready": run.flow_state.get("needs_ready", False)}
                    elif saved.values.get("run_id") != run_id:
                        raise StopResearch("Checkpoint does not match this run", "failed")
                    elif (run.flow_state.get("approved_ids") or run.flow_state.get("needs_ready")) and any(task.interrupts for task in saved.tasks):
                        initial = Command(resume=True)
                    if saved.values and not saved.next:
                        state = saved.values
                    else:
                        state = graph.invoke(initial, config, durability="sync")
                    if state.get("__interrupt__"):
                        return self.pause(owner_id, run_id, state["__interrupt__"][0].value["kind"], int((perf_counter() - started) * 1000))
                self.guard(owner_id, run_id)
                dispatched = state["result"].get("import_dispatch")
                return self.finish(owner_id, run_id, "importing" if dispatched else "complete", "Approved papers are importing" if dispatched else "Research answer is ready", state["result"], int((perf_counter() - started) * 1000))
            except StopResearch as exc:
                return self.finish(owner_id, run_id, exc.status, str(exc), elapsed_ms=int((perf_counter() - started) * 1000))
            except HTTPException:
                raise
            except Exception as exc:
                logger.warning("Research execution failed run=%s provider=%s error_type=%s status=%s", run_id, CONFIG.AGENT_PROVIDER, type(exc).__name__, getattr(exc, "status_code", None) or getattr(exc, "code", None))
                message = provider_error_message(exc, "DeepSeek" if CONFIG.AGENT_PROVIDER == "DEEPSEEK" else "Gemini")
                return self.finish(owner_id, run_id, "failed", message, elapsed_ms=int((perf_counter() - started) * 1000))

    def cancel(self, owner_id: str, run_id: str):
        """Persist cancellation immediately; active calls stop at the next boundary."""
        with self.factory.begin() as db:
            run = owned_run(db, owner_id, run_id, lock=True)
            if run.status not in TERMINAL:
                run.cancel_requested, run.message = True, "Cancellation requested; waiting for the current action"
        with self.lock(f"openpaper:research:{run_id}", wait=False) as acquired:
            if acquired:
                return self.finish(owner_id, run_id, "cancelled", "Research cancelled")
        with self.factory() as db:
            return run_payload(db, owned_run(db, owner_id, run_id))

    def delete_chat_runs(self, db, owner_id: str, chat_id: str):
        """Delete terminal graph threads and their records with an owned chat."""
        runs = db.scalars(select(ResearchRun).where(ResearchRun.owner_id == owner_id, ResearchRun.chat_id == chat_id)).all()
        if any(run.status not in TERMINAL for run in runs):
            raise HTTPException(409, "Finish or cancel research before deleting this chat")
        if runs:
            try:
                with self.checkpoints() as saver:
                    for run in runs:
                        saver.delete_thread(run.id)
            except Exception as exc:
                raise HTTPException(503, "Research history cleanup unavailable; retry deletion") from exc
            ids = [run.id for run in runs]
            db.execute(delete(PublicationCandidate).where(PublicationCandidate.run_id.in_(ids)))
            db.execute(delete(ResearchToolCall).where(ResearchToolCall.run_id.in_(ids)))
            db.execute(delete(ResearchRun).where(ResearchRun.id.in_(ids)))
