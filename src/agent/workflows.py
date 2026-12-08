"""Discovery approval and one-pass evidence repair for the existing graph."""

import json
from time import perf_counter

from langgraph.types import interrupt
from sqlalchemy import select

from src.agent.contracts import DiscoveryAssessment, EvidenceAssessment
from src.agent.errors import StopResearch
from src.core.config import CONFIG
from src.workers.jobs import aware
from src.core.models import PublicationCandidate, ResearchToolCall, utc_now


class PublicationWorkflow:
    """Extend ResearchService with explicit, bounded publication workflow nodes."""

    def cached_step(self, owner_id, run_id, key, name, function, *, kind="model"):
        """Persist one internal assessment/read action before its graph checkpoint."""
        self.guard(owner_id, run_id)
        with self.factory.begin() as db:
            existing = db.scalar(select(ResearchToolCall).where(ResearchToolCall.run_id == run_id, ResearchToolCall.call_id == key))
            if existing:
                if existing.output is None:
                    raise StopResearch("A research action was interrupted before saving; start a new question", "failed")
                return existing.output
            run = self.lookup(db, owner_id, run_id, lock=True)
            field, limit = ("model_calls", run.model_limit) if kind == "model" else ("tool_calls", run.tool_limit)
            if getattr(run, field) >= limit:
                raise StopResearch("Research review/action budget exhausted")
            setattr(run, field, getattr(run, field) + 1)
            run.message = {"assess_discovery": "Checking topic and date coverage", "assess_evidence": "Checking evidence coverage", "refine_library": "Retrieving missing evidence"}.get(name, name)
            record = ResearchToolCall(run_id=run_id, call_id=key, name=name, arguments={"internal_step": key})
            db.add(record)
            db.flush()
            record_id = record.id
        started = perf_counter()
        try:
            output = function()
        except Exception:
            with self.factory.begin() as db:
                record = db.get(ResearchToolCall, record_id)
                record.status, record.output = "failed", {"error": "Research assessment/action failed"}
                record.elapsed_ms = int((perf_counter() - started) * 1000)
            raise
        with self.factory.begin() as db:
            record = db.get(ResearchToolCall, record_id)
            record.output, record.status = output, "complete"
            record.elapsed_ms = int((perf_counter() - started) * 1000)
        self.guard(owner_id, run_id)
        return output

    def saved_step(self, run_id, key):
        """Allow a committed assessment to replay even after its last budget slot."""
        with self.factory() as db:
            record = db.scalar(select(ResearchToolCall).where(ResearchToolCall.run_id == run_id, ResearchToolCall.call_id == key))
            return record is not None and record.output is not None

    def prepare_step(self, owner_id, run_id, state):
        """Persist an explicit pending question when selected imports are not ready."""
        run, _ = self.guard(owner_id, run_id)
        if state.get("await_ready"):
            interrupt({"kind": "waiting_papers", "message": "No selected papers are ready; resume when at least one is ready"})
            run, _ = self.guard(owner_id, run_id)
            if not run.document_scope:
                raise StopResearch("No selected papers are ready yet")
        return {"await_ready": False}

    def discovery_check(self, owner_id, run_id, state):
        """Evaluate real metadata, preserving immutable year filters across revision."""
        run, _ = self.guard(owner_id, run_id)
        result = state["discovery_result"]
        number = state.get("discovery_pass", 1)
        candidates = result.get("papers", [])
        if run.model_calls >= run.model_limit and not self.saved_step(run_id, f"check:discovery:{number}"):
            return {"refine_discovery": False, "discovery_gaps": ["Discovery review budget exhausted; only previously checked results are shown"]}
        prompt = json.dumps({"task": "Evaluate the supplied paper metadata against the original request. Rank relevant_ids from strongest to weakest topic match, using only IDs from results. For impact requests consider citation counts when available. If coverage is inadequate propose revised search phrases for one additional search. Preserve date restrictions. Never claim exhaustive coverage.",
            "original_request": run.question, "year_filters": run.flow_state["filters"], "results": candidates}, ensure_ascii=False)
        check = self.cached_step(owner_id, run_id, f"check:discovery:{number}", "assess_discovery",
            lambda: self.controller.assess(prompt, DiscoveryAssessment, run.model, timeout=self.remaining(run)))
        check = DiscoveryAssessment.model_validate(check).model_dump(mode="json")
        ids = {item["id"] for item in candidates}
        if not set(check["relevant_ids"]).issubset(ids):
            raise StopResearch("Discovery review returned an unknown paper ID", "failed")
        with self.factory.begin() as db:
            rows = db.scalars(select(PublicationCandidate).where(PublicationCandidate.run_id == run_id, PublicationCandidate.id.in_(check["relevant_ids"]))).all()
            for row in rows:
                row.relevant = True
            record = self.lookup(db, owner_id, run_id)
            source_gaps = list(dict.fromkeys(record.flow_state.get("source_gaps", []) + result.get("source_gaps", [])))
            order = list(dict.fromkeys(check["relevant_ids"] + record.flow_state.get("candidate_order", [])))
            record.flow_state = {**record.flow_state, "discovery_gaps": source_gaps + check["gaps"], "source_gaps": source_gaps,
                "candidate_order": order[:record.flow_state.get("result_limit", len(order))], "search_passes": number}
        inadequate = not check["adequate"] or not check["relevant_ids"]
        revised = check["revised_keywords"]
        return {"refine_discovery": inadequate and number == 1 and bool(revised), "revised_keywords": revised,
            "discovery_gaps": source_gaps + (check["gaps"] or (["No relevant papers were identified"] if not check["relevant_ids"] else []))}

    def discovery_refine(self, owner_id, run_id, state):
        """Search once more using the same registered tool and unchanged filters."""
        run, papers = self.guard(owner_id, run_id)
        call = {"id": "discovery-refinement", "name": run.flow_state.get("search_tool", "search_arxiv"), "arguments": {"keywords": state["revised_keywords"]}, "provider_id": None}
        result = self.execute_tool(owner_id, run, papers, call)
        if "error" in result:
            raise StopResearch("The refined paper search failed; try again later", "failed")
        return {"discovery_result": result, "discovery_pass": 2, "refine_discovery": False}

    def selection_step(self, owner_id, run_id, state):
        """Pause for validated user selection; node replay has no acquisition effect."""
        self.guard(owner_id, run_id)
        with self.factory() as db:
            run = self.lookup(db, owner_id, run_id)
            papers = db.scalars(select(PublicationCandidate).where(PublicationCandidate.run_id == run_id, PublicationCandidate.relevant.is_(True))).all()
            order = run.flow_state.get("candidate_order")
            if order is not None:
                papers = [paper for paper in papers if paper.id in order]
        if not papers:
            gaps = state.get("discovery_gaps", [])
            answer = "No relevant papers were identified within the search budget."
            if gaps:
                answer += " Search limits: " + " ".join(gaps)
            return {"result": {"answer": answer, "sources": [], "discovery_gaps": gaps}}
        available = [paper.id for paper in papers if paper.arxiv_id]
        if not available or not CONFIG.ARXIV_IMPORT_ENABLED:
            message = "Automatic imports are disabled." if available else "These results have no verified arXiv PDF for automatic import."
            return {"result": {"answer": f"Review the discovered papers below. {message}", "sources": []}}
        interrupt({"kind": "paper_selection", "message": "Choose the papers to download and ingest", "candidate_ids": available})
        with self.factory() as db:
            run = self.lookup(db, owner_id, run_id)
            if not run.flow_state.get("approved_ids"):
                raise StopResearch("Paper import requires a validated user approval", "failed")
        return {"selection_approved": True}

    def import_step(self, owner_id, run_id, state):
        """Publish only already-committed approved imports, then return immediately."""
        run, _ = self.guard(owner_id, run_id)
        with self.factory() as db:
            records = db.scalars(select(PublicationCandidate).where(PublicationCandidate.run_id == run_id, PublicationCandidate.id.in_(run.flow_state["approved_ids"]))).all()
            imports = {record.import_id for record in records}
            if None in imports:
                raise StopResearch("Approved import reservations are incomplete", "failed")
        for import_id in imports:
            try:
                self.import_publisher(import_id)
            except Exception:
                pass  # SQL outbox dispatch recovers independently of this node.
        return {"result": {"answer": f"Approved {len(records)} papers for background import. Ready papers can answer questions while the others load.", "sources": [], "import_dispatch": True}}

    def evidence_check(self, owner_id, run_id, state):
        """Check original subquestions/comparison against actual retrieved chunk text."""
        run, papers = self.guard(owner_id, run_id)
        candidate = state["candidate_result"]
        number = state.get("evidence_pass", 1)
        evidence = candidate.get("evidence", [])
        gaps = state.get("evidence_gaps", [])
        if number > 1 and not state.get("new_evidence", True):
            gaps = gaps or ["The additional retrieval pass found no new evidence"]
            return {"result": self.public_answer(run, candidate, gaps, True), "refine_evidence": False}
        if run.model_calls >= run.model_limit and not self.saved_step(run_id, f"check:evidence:{number}"):
            # Earlier gaps may have been resolved by the new chunks. Report
            # uncertainty, rather than asserting those old gaps still exist.
            remaining_gaps = ["Refined evidence could not be reviewed within the model-call budget" if number > 1 else "Evidence review budget exhausted"]
            return {"result": self.public_answer(run, candidate, remaining_gaps, number > 1), "refine_evidence": False}
        remaining, excerpts = 24000, []
        for item in evidence:
            text = item.get("text", "")[:remaining]
            excerpts.append({"source": item["source"], "text": text})
            remaining -= len(text)
            if remaining <= 0:
                break
        prompt = json.dumps({"task": "Determine whether the actual retrieved evidence supports the original question and every requested subquestion within the ready selected scope. For comparisons, require evidence from the ready requested papers and check the dimensions being compared. An eloquent answer alone is not sufficient. Papers listed as excluded are already disclosed to the user: do not demand retrieval of those pending/failed papers or refine solely because they are unavailable. Identify concrete gaps in the available evidence; if needed give one focused revised retrieval question and optional focus_document_ids from selected_papers. No external search or invented facts.",
            "original_question": run.question, "server_history": run.history,
            "selected_papers": [{"id": p.id, "file_name": p.file_name} for p in papers],
            "excluded_selected_papers": run.flow_state.get("scope_report", {}).get("excluded_papers", []),
            "answer": candidate["answer"], "retrieved_evidence": excerpts}, ensure_ascii=False)
        check = self.cached_step(owner_id, run_id, f"check:evidence:{number}", "assess_evidence",
            lambda: self.controller.assess(prompt, EvidenceAssessment, run.model, timeout=self.remaining(run)))
        check = EvidenceAssessment.model_validate(check).model_dump(mode="json")
        if not evidence:
            check["adequate"] = False
            check["gaps"] = check["gaps"] + ["No supporting chunks were retrieved"]
        focus = {str(value) for value in check["focus_document_ids"]}
        if not focus.issubset(run.document_scope):
            raise StopResearch("Evidence review requested papers outside the selected scope", "failed")
        # A model cannot declare a comparison covered when an entire selected
        # paper is absent from the retrieved evidence.
        import re
        covered = {item["source"].get("document_id") for item in evidence}
        missing = set(run.document_scope) - covered
        if len(run.document_scope) > 1 and re.search(r"\b(compare|comparison|contrast|across|between|versus)\b", run.question, re.I) and missing:
            check["adequate"] = False
            check["gaps"] = check["gaps"] + ["No retrieved evidence for: " + ", ".join(p.file_name for p in papers if p.id in missing)]
            focus = missing
        if not check["adequate"] and number == 1:
            if run.tool_calls >= run.tool_limit and not self.saved_step(run_id, "evidence-refinement"):
                return {"result": self.public_answer(run, candidate, check["gaps"] + ["Retrieval action budget exhausted"], False),
                        "refine_evidence": False}
            return {"refine_evidence": True, "evidence_gaps": check["gaps"] or ["Evidence does not cover the requested details"],
                "retrieval_revision": check["revised_question"] or run.question + " " + " ".join(check["gaps"]),
                "focus_ids": sorted(focus or set(run.document_scope))}
        gaps = [] if check["adequate"] else check["gaps"] or ["Some requested details remain unsupported"]
        return {"result": self.public_answer(run, candidate, gaps, number > 1), "refine_evidence": False}

    def evidence_refine(self, owner_id, run_id, state):
        """Retrieve once within the same scope and synthesize from the evidence union."""
        run, _ = self.guard(owner_id, run_id)
        prior = state["candidate_result"].get("evidence", [])
        index_evidence = [{"source": {**item["source"], "document_id": run.document_scope[item["source"]["document_id"]]}, "text": item["text"]} for item in prior]
        focus = state["focus_ids"]
        if not set(focus).issubset(run.document_scope):
            raise StopResearch("Refinement cannot expand the authorized paper selection", "failed")

        def retrieve():
            """Use the RAG's existing retrieval/reranking path; do not rerank its union."""
            answer = self.rag.refine_response(query=run.question, retrieval_query=state["retrieval_revision"], previous_evidence=index_evidence,
                document_ids=[run.document_scope[key] for key in focus], chat_history=run.history, previous_answer=state["candidate_result"]["answer"])
            return self.map_result(answer, {v: k for k, v in run.document_scope.items()}, evidence=True)

        answer = self.cached_step(owner_id, run_id, "evidence-refinement", "refine_library", retrieve, kind="tool")
        keys = lambda entries: {(item["source"].get("document_id"), item["source"].get("chunk_index")) for item in entries}
        return {"candidate_result": answer, "evidence_pass": 2, "refine_evidence": False, "new_evidence": bool(keys(answer.get("evidence", [])) - keys(prior))}

    @staticmethod
    def remaining(run):
        """Bound individual controller requests by the remaining active run time."""
        return min(CONFIG.LLM_TIMEOUT_SECONDS, max(0.001, (aware(run.deadline) - utc_now()).total_seconds()))

    @staticmethod
    def public_answer(run, candidate, gaps, refined):
        """Publish answers/citations and honest gaps without exposing raw chunk text."""
        answer = candidate["answer"]
        if gaps:
            answer += "\n\nEvidence limits: " + "; ".join(gaps)
        return {"answer": answer, "sources": candidate["sources"], "evidence_gaps": gaps,
            "evidence_refined": refined, "scope": run.flow_state.get("scope_report", {})}
