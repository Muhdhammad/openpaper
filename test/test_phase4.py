"""Discovery/approval, selected-ready questioning and evidence-repair regressions."""

from contextlib import nullcontext
from datetime import timedelta
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest
from uuid import uuid4

from fastapi.testclient import TestClient
from sqlalchemy import select

from app import CHAT_STREAM_TYPE, create_app
from src.workers.acquisition import acquire, dispatch_imports, refresh_imports
from src.agent.service import ResearchService
from src.core.config import CONFIG
from src.core.models import Chat, IngestionJob, Paper, PublicationImport, ResearchRun, utc_now
import test_phase3 as fixtures


def metadata(identifier="2401.01234v1", title="AI agents in research"):
    """Represent parsed arXiv data without contacting a remote source in unit tests."""
    return {"arxiv_id": identifier, "title": title, "abstract": "Autonomous language-model agents and planning.",
        "authors": ["Fixture Author"], "published": "2024-01-02T00:00:00+00:00", "updated": "2024-01-02T00:00:00+00:00"}


class PublicationFlowTests(unittest.TestCase):
    """Use actual signed-JWT routes and StateGraph interrupts with source fixtures."""

    setUpClass = classmethod(fixtures.Phase3Tests.setUpClass.__func__)
    token, headers = fixtures.Phase3Tests.token, fixtures.Phase3Tests.headers
    answer, ready_paper = fixtures.Phase3Tests.answer, fixtures.Phase3Tests.ready_paper

    def setUp(self):
        fixtures.Phase3Tests.setUp(self)
        self.stack.enter_context(patch.multiple(CONFIG, ARXIV_DISCOVERY_ENABLED=True, ARXIV_IMPORT_ENABLED=True, EVIDENCE_REFINEMENT_ENABLED=False))
        self.source, self.import_publisher = Mock(), Mock()
        self.rag.retriever = None
        self.source.search.return_value = [metadata(), metadata("2402.02345v2", "Planning with AI agents")]
        self.source.download.side_effect = self.download
        self.controller.decide.return_value = fixtures.decision("search_papers", {"keywords": ["AI agents"]})
        self.controller.assess.side_effect = self.assess
        self.service = self.fresh_service()
        self.application = create_app(factory=self.factory, services={"index": self.index, "rag": self.rag}, publisher=self.publisher, research=self.service)
        self.client = self.stack.enter_context(TestClient(self.application))

    def new_service(self):
        """Provide the inherited fixture's early service before publication setup."""
        return fixtures.Phase3Tests.new_service(self)

    def fresh_service(self):
        """Construct a restarted service sharing only SQL and saved graph state."""
        return ResearchService(self.factory, self.rag, controller=self.controller, source=self.source, import_publisher=self.import_publisher,
            checkpoints=lambda: nullcontext(self.saver), lock=lambda *a, **k: nullcontext(True))

    def assess(self, prompt, schema, model, **kwargs):
        """Mark actual returned candidate IDs as relevant, without invented IDs."""
        data = json.loads(prompt)
        return {"adequate": True, "relevant_ids": [item["id"] for item in data["results"]], "gaps": [], "revised_keywords": []}

    @staticmethod
    def download(identifier, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"%PDF-" + identifier.encode())

    def discovery(self):
        created = self.client.post("/research-runs", headers=self.headers(), json={"query": "Find me papers on AI agents between 2020-26", "workflow": "discover"})
        self.assertEqual(created.status_code, 202, created.text)
        run = created.json()
        finished = self.client.post(f"/research-runs/{run['id']}/resume", headers=self.headers())
        self.assertEqual(finished.status_code, 200, finished.text)
        return finished.json()

    def approve(self, run, ids=None):
        return self.client.post(f"/research-runs/{run['id']}/approve", headers=self.headers(), json={"selected_ids": ids if ids is not None else [item["id"] for item in run["papers"]]})

    def ready_import(self, import_id):
        """Simulate the separate verified ingestion completion after real reservation."""
        acquire(import_id, factory=self.factory, source=self.source, publisher=self.publisher, lock=lambda *a, **k: nullcontext(True))
        with self.factory.begin() as db:
            imported = db.get(PublicationImport, import_id)
            job = db.get(IngestionJob, imported.job_id)
            paper = db.get(Paper, imported.document_id)
            job.status, job.progress = "complete", 100
            paper.status, paper.expected_chunks = "ready", 3
        refresh_imports(self.factory)
        return paper

    def test_empty_library_discovers_with_stable_years_then_pauses_before_download(self):
        run = self.discovery()
        self.assertEqual(run["status"], "awaiting_selection")
        self.assertEqual(len(run["papers"]), 2)
        self.assertEqual(run["ranked_paper_count"], 2)
        library_step = run["actions"][0]["search_activity"][0]
        self.assertEqual((library_step["source"], library_step["status"], library_step["count"]), ("Library", "complete", 0))
        self.assertEqual(run["filters"], {"start_year": 2020, "end_year": 2026, "date_basis": "publication_year"})
        self.source.download.assert_not_called()
        self.import_publisher.assert_not_called()
        with self.factory() as db:
            self.assertIsNone(db.get(Chat, run["chat_id"]).pending_request_id)
        self.rag.generate_response.assert_not_called()

    def test_owned_discovery_uses_library_copy_and_keeps_external_doi_results(self):
        own = self.ready_paper(name="AI agents in research.pdf")
        foreign = self.ready_paper("user_bob", name="Planning with AI agents.pdf")
        self.rag.retriever = Mock()
        self.rag.retriever.search.return_value = ([
            SimpleNamespace(payload={"document_id": foreign.index_document_id, "text": "Foreign passage"}),
            SimpleNamespace(payload={"document_id": own.index_document_id, "text": "Owned passage"}),
        ], 0)
        self.source.search.return_value = [metadata(), {
            "doi": "10.1234/external", "title": "External research", "year": 2024, "origins": ["Crossref"],
            "oa_pdf_url": "https://repository.example/external.pdf",
        }, {
            "google_scholar_id": "Example-id_1", "google_scholar_cluster": "1234567890",
            "title": "Google Scholar result", "year": 2024, "origins": ["Google Scholar"],
            "oa_pdf_url": "https://user@repository.example/full.pdf", "oa_landing_url": "https://repository.example/full-text",
        }]
        run = self.discovery()
        library, external, google = run["papers"]
        self.assertTrue(library["from_library"])
        self.assertEqual((library["document_id"], library["origins"], library["importable"]), (own.id, ["Library"], False))
        self.assertEqual(external["abstract_url"], "https://doi.org/10.1234/external")
        self.assertEqual(external["pdf_url"], "https://repository.example/external.pdf")
        self.assertFalse(external["importable"])
        self.assertEqual(google["abstract_url"], "https://scholar.google.com/scholar?cluster=1234567890")
        self.assertIsNone(google["pdf_url"])
        self.assertEqual(google["open_full_text_url"], "https://repository.example/full-text")
        self.assertNotIn("repository.example", self.controller.assess.call_args.args[0])
        saved = self.client.put(f"/research-runs/{run['id']}/papers/{external['id']}/bookmark", headers=self.headers())
        self.assertEqual(saved.status_code, 200, saved.text)
        bookmarks = self.client.get("/paper-library", headers=self.headers()).json()["saved"]
        self.assertEqual(bookmarks[0]["pdf_url"], external["pdf_url"])
        self.assertEqual(self.rag.retriever.search.call_args.kwargs["document_ids"], [own.index_document_id])
        self.import_publisher.assert_not_called()
        self.assertEqual(self.client.get(f"/paper-library/{own.id}", headers=self.headers()).status_code, 200)

    def test_library_only_search_completes_without_approval(self):
        own = self.ready_paper(name="AI agents in research.pdf")
        self.source.search.return_value = [metadata()]
        run = self.discovery()
        self.assertEqual(run["status"], "complete")
        self.assertEqual([p["document_id"] for p in run["papers"]], [own.id])
        self.assertEqual(run["selection_ids"], [])
        self.import_publisher.assert_not_called()

    def test_approval_after_restart_is_owned_and_replay_safe(self):
        run = self.discovery()
        self.service = self.fresh_service()
        self.application.state.research = self.service
        with self.factory.begin() as db:
            db.get(ResearchRun, run["id"]).deadline = utc_now() - timedelta(hours=2)
        foreign = self.client.post(f"/research-runs/{run['id']}/approve", headers=self.headers("user_bob"), json={"selected_ids": [run["papers"][0]["id"]]})
        self.assertEqual(foreign.status_code, 404)
        first = self.approve(run)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json()["status"], "importing")
        self.assertEqual(self.approve(run).status_code, 200)
        with self.factory() as db:
            self.assertEqual(len(db.scalars(select(PublicationImport)).all()), 2)
        self.assertEqual(self.approve(run, [run["papers"][0]["id"]]).status_code, 409)
        self.source.download.assert_not_called()

    def test_unlisted_candidates_and_urls_cannot_authorize_download(self):
        run = self.discovery()
        self.assertEqual(self.approve(run, [str(uuid4())]).status_code, 404)
        self.assertEqual(self.client.post(f"/research-runs/{run['id']}/approve", headers=self.headers(), json={"selected_ids": [], "url": "http://127.0.0.1/secret"}).status_code, 422)
        self.source.download.assert_not_called()

    def test_dismissal_is_owned_and_keeps_saved_and_approved_paper(self):
        run = self.discovery()
        paper = run["papers"][0]
        base = f"/research-runs/{run['id']}/papers/{paper['id']}"
        headers = self.headers()
        bookmark = self.client.put(f"{base}/bookmark", headers=headers)
        self.assertEqual(bookmark.status_code, 200)
        self.assertEqual(self.approve(run, [paper["id"]]).status_code, 200)
        self.assertEqual(self.client.post(f"{base}/dismissal", headers=self.headers("user_bob")).status_code, 404)
        for _ in range(2):
            response = self.client.post(f"{base}/dismissal", headers=headers)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["dismissed_ids"], [paper["id"]])
        current = self.client.get(f"/research-runs/{run['id']}", headers=headers).json()
        self.assertEqual(current["dismissed_ids"], [paper["id"]])
        self.assertEqual(current["selection_ids"], [paper["id"]])
        saved = self.client.get("/paper-library", headers=headers).json()["saved"]
        self.assertIn(bookmark.json()["id"], [item["bookmark_id"] for item in saved])

    def test_scholar_only_card_is_visible_and_cannot_be_imported(self):
        self.source.search.return_value.append({"scholar_id": "a" * 40, "title": "Methods review",
            "year": 2024, "origins": ["Forward citation"], "abstract": "", "authors": []})
        run = self.discovery()
        card = next(p for p in run["papers"] if not p["importable"])
        self.assertIsNone(card["first_submitted"])
        self.assertIsNone(card["pdf_url"])
        self.assertEqual(card["abstract_url"], "https://www.semanticscholar.org/paper/" + "a" * 40)
        self.assertEqual(self.approve(run, [card["id"]]).status_code, 422)
        self.assertEqual(self.approve(run, [p["id"] for p in run["papers"] if p["importable"]]).status_code, 200)

    def test_top_one_metadata_only_result_can_be_selected_without_an_import(self):
        from src.discovery.paper_search import DiscoveryResult
        self.source.search.return_value = DiscoveryResult(
            papers=[{"scholar_id": "a" * 40, "title": "Review of agent frameworks", "year": 2024,
                     "origins": ["Semantic Scholar"], "abstract": "", "authors": []}, metadata()],
            gaps=["Tavily was rate limited for this search."])
        created = self.client.post("/research-runs", headers=self.headers(), json={"query": "Find the top 1 papers about agent frameworks in the last 5 years"}).json()
        run = self.client.post(f"/research-runs/{created['id']}/resume", headers=self.headers()).json()
        self.assertEqual(run["status"], "awaiting_selection")
        self.assertEqual([p["title"] for p in run["papers"]], ["Review of agent frameworks"])
        self.assertIn("Tavily was rate limited for this search.", run["discovery_gaps"])
        selected = [run["papers"][0]["id"]]
        accepted = self.client.post(f"/research-runs/{run['id']}/approve", headers=self.headers(),
                                    json={"selected_ids": selected, "include_metadata": True})
        self.assertEqual(accepted.status_code, 200, accepted.text)
        self.assertEqual(accepted.json()["status"], "complete")
        self.assertEqual(accepted.json()["selection_ids"], selected)
        self.assertFalse(accepted.json()["papers"][0]["selected"])
        self.import_publisher.assert_not_called()

    def test_bookmark_ingests_without_adding_to_the_chat_selection(self):
        run = self.discovery()
        first, second = run["papers"]
        endpoint = f"/research-runs/{run['id']}/papers/{first['id']}/bookmark"
        self.assertEqual(self.client.put(endpoint, headers=self.headers("user_bob")).status_code, 404)
        response = self.client.put(endpoint, headers=self.headers())
        self.assertEqual(response.status_code, 200, response.text)
        saved = response.json()
        self.assertEqual(self.client.put(endpoint, headers=self.headers()).json(), saved)
        self.assertEqual(self.client.get("/paper-library", headers=self.headers("user_bob")).json(), {"papers": [], "saved": []})
        self.ready_import(saved["import_id"])

        approval = self.approve(run, [second["id"]]).json()
        self.assertEqual(approval["selection_ids"], [second["id"]])
        self.assertFalse(approval["papers"][0]["selected"])
        self.assertEqual(approval["papers"][0]["status"], "ready")
        self.assertEqual(approval["papers"][0]["bookmark_id"], saved["id"])
        self.ready_import(approval["papers"][1]["import_id"])
        self.assertEqual(self.client.delete(f"/chats/{run['chat_id']}", headers=self.headers()).status_code, 200)
        library = self.client.get("/paper-library", headers=self.headers()).json()
        self.assertEqual({paper["title"] for paper in library["papers"]}, {first["title"], second["title"]})
        self.assertEqual([(paper["id"], paper["status"]) for paper in library["saved"]], [(saved["id"], "ready")])
        bookmark = f"/paper-library/bookmarks/{saved['id']}"
        self.client.delete(bookmark, headers=self.headers("user_bob"))
        self.assertEqual(len(self.client.get("/paper-library", headers=self.headers()).json()["saved"]), 1)
        self.client.delete(bookmark, headers=self.headers())
        library = self.client.get("/paper-library", headers=self.headers()).json()
        self.assertEqual(library["saved"], [])
        self.assertEqual(len(library["papers"]), 2)

    def test_old_discovery_checkpoint_keeps_arxiv_tool_contract(self):
        created = self.client.post("/research-runs", headers=self.headers(), json={"query": "Find papers on AI", "workflow": "discover"}).json()
        with self.factory.begin() as db:
            row = db.get(ResearchRun, created["id"])
            row.flow_state = {k: v for k, v in row.flow_state.items() if k != "search_tool"}
        self.controller.decide.return_value = fixtures.decision("search_arxiv", {"keywords": ["AI"]})
        run = self.fresh_service().advance("user_alice", created["id"])
        self.assertEqual(run["status"], "awaiting_selection")
        self.assertEqual(list(self.controller.decide.call_args.kwargs["tools"]), ["search_arxiv"])

    def test_discovery_refines_once_and_preserves_original_date_constraints(self):
        self.source.search.side_effect = [[metadata(title="Biological ant agents")], [metadata("2403.03456v1")]]

        def assess(prompt, *a, **k):
            rows = json.loads(prompt)["results"]
            return {"adequate": self.controller.assess.call_count > 1, "relevant_ids": [rows[0]["id"]] if self.controller.assess.call_count > 1 else [],
                "gaps": [] if self.controller.assess.call_count > 1 else ["Wrong research topic"], "revised_keywords": ["language model autonomous agents"]}

        self.controller.assess.side_effect = assess
        run = self.discovery()
        self.assertEqual(run["status"], "awaiting_selection")
        self.assertEqual(self.source.search.call_count, 2)
        self.assertEqual(self.source.search.call_args_list[0].args[1], self.source.search.call_args_list[1].args[1])
        self.assertEqual(run["model_calls"], 3)
        self.assertEqual(len(run["papers"]), 1)

    def test_acquisition_reserves_normal_ingestion_and_duplicate_delivery_is_harmless(self):
        run = self.approve(self.discovery()).json()
        import_id = run["papers"][0]["import_id"]
        acquire(import_id, factory=self.factory, source=self.source, publisher=self.publisher, lock=lambda *a, **k: nullcontext(True))
        acquire(import_id, factory=self.factory, source=self.source, publisher=self.publisher, lock=lambda *a, **k: nullcontext(True))
        self.assertEqual(self.source.download.call_count, 1)
        self.assertEqual(self.publisher.call_count, 1)
        with self.factory() as db:
            imported = db.get(PublicationImport, import_id)
            self.assertEqual(imported.status, "ingesting")
            self.assertEqual(db.get(IngestionJob, imported.job_id).owner_id, "user_alice")
            self.assertEqual(db.get(Paper, imported.document_id).status, "queued")

    def test_ready_subset_answers_while_other_selected_paper_loads(self):
        run = self.approve(self.discovery()).json()
        ready = self.ready_import(run["papers"][0]["import_id"])
        self.controller.decide.return_value = fixtures.decision()
        response = self.client.post("/research-runs", headers=self.headers(), json={"query": "Compare the methods", "publication_run_id": run["id"]}).json()
        answered = self.client.post(f"/research-runs/{response['id']}/resume", headers=self.headers()).json()
        self.assertEqual(answered["status"], "complete")
        self.assertEqual(self.rag.generate_response.call_args.kwargs["document_ids"], [ready.index_document_id])
        self.assertEqual(len(answered["scope"]["included_papers"]), 1)
        self.assertEqual(len(answered["scope"]["excluded_papers"]), 1)
        foreign = self.client.post("/query", headers=self.headers("user_bob"), json={"query": "secret", "publication_run_id": run["id"]})
        self.assertEqual(foreign.status_code, 404)

    def test_pending_question_survives_wait_and_resumes_only_after_ready(self):
        source = self.approve(self.discovery()).json()
        self.controller.decide.return_value = fixtures.decision()
        question = self.client.post("/research-runs", headers=self.headers(), json={"query": "Explain the methods", "publication_run_id": source["id"]}).json()
        waiting = self.client.post(f"/research-runs/{question['id']}/resume", headers=self.headers()).json()
        self.assertEqual(waiting["status"], "waiting_papers")
        self.rag.generate_response.assert_not_called()
        again = self.fresh_service().advance("user_alice", question["id"])
        self.assertEqual(again["status"], "waiting_papers")
        self.ready_import(source["papers"][0]["import_id"])
        result = self.fresh_service().advance("user_alice", question["id"])
        self.assertEqual(result["status"], "complete")
        self.assertEqual(len(result["scope"]["included_papers"]), 1)

    def test_evidence_gap_refines_once_and_unresolved_gap_is_disclosed(self):
        self.stack.enter_context(patch.object(CONFIG, "EVIDENCE_REFINEMENT_ENABLED", True))
        paper = self.ready_paper()
        self.controller.decide.return_value = fixtures.decision()
        first = {"source": {"paper": "same.pdf", "document_id": paper.index_document_id, "chunk_index": 0}, "text": "Method details only."}
        second = {"source": {"paper": "same.pdf", "document_id": paper.index_document_id, "chunk_index": 1}, "text": "Some experimental results."}
        self.rag.generate_response.return_value = {"answer": "Initial grounded answer", "sources": [first["source"]], "evidence": [first]}
        self.rag.generate_response.side_effect = None
        self.rag.refine_response.return_value = {"answer": "Refined grounded answer", "sources": [first["source"], second["source"]], "evidence": [first, second]}
        self.controller.assess.side_effect = [{"adequate": False, "gaps": ["Missing evaluation data"], "revised_question": "Find experimental evaluation results", "focus_document_ids": [paper.id]},
            {"adequate": False, "gaps": ["Baseline metric remains unavailable"], "revised_question": "try again", "focus_document_ids": []}]
        created = self.client.post("/research-runs", headers=self.headers(), json={"query": "Explain the method and evaluation"}).json()
        response = self.client.post(f"/research-runs/{created['id']}/resume", headers={**self.headers(), "Accept": CHAT_STREAM_TYPE})
        self.assertEqual(response.headers["content-type"], "application/json")
        self.assertNotIn("Initial grounded answer", response.text)
        result = response.json()
        self.assertEqual(result["status"], "complete", result)
        self.assertEqual(self.rag.refine_response.call_count, 1)
        self.assertEqual(result["result"]["evidence_gaps"], ["Baseline metric remains unavailable"])
        self.assertTrue(result["result"]["answer"].startswith("Refined grounded answer"))
        self.assertIn("Evidence limits", result["result"]["answer"])
        self.assertNotIn("evidence", result["result"])
        saved = self.client.get(f"/chats/{created['chat_id']}", headers=self.headers()).json()["messages"]
        self.assertEqual(saved[-1]["text"], result["result"]["answer"])
        self.source.search.assert_not_called()

    def test_newly_ready_paper_does_not_enter_an_inflight_answer_snapshot(self):
        source = self.approve(self.discovery()).json()
        first = self.ready_import(source["papers"][0]["import_id"])
        self.controller.decide.return_value = fixtures.decision()

        def answer(**kwargs):
            self.ready_import(source["papers"][1]["import_id"])
            return self.answer(**kwargs)

        self.rag.generate_response.side_effect = answer
        created = self.client.post("/research-runs", headers=self.headers(), json={"query": "Explain methods", "publication_run_id": source["id"]}).json()
        result = self.client.post(f"/research-runs/{created['id']}/resume", headers=self.headers()).json()
        self.assertEqual(result["status"], "complete")
        self.assertEqual([s["document_id"] for s in result["result"]["sources"]], [first.id])
        self.assertEqual(len(result["scope"]["excluded_papers"]), 1)
        self.assertIn("excluded from this answer", result["result"]["answer"])

    def test_explicit_empty_approved_selection_never_becomes_all_ready_papers(self):
        source = self.approve(self.discovery()).json()
        self.ready_import(source["papers"][0]["import_id"])
        self.controller.decide.reset_mock()
        self.rag.generate_response.reset_mock()
        created = self.client.post("/research-runs", headers=self.headers(), json={"query": "Question", "publication_run_id": source["id"], "publication_ids": []}).json()
        result = self.client.post(f"/research-runs/{created['id']}/resume", headers=self.headers()).json()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["scope"]["included_papers"], [])
        self.controller.decide.assert_not_called()
        self.rag.generate_response.assert_not_called()
        self.assertEqual(self.client.post("/query", headers=self.headers(), json={"query": "Question", "publication_ids": []}).status_code, 422)

    def test_transient_acquisition_exhausts_budget_and_requires_explicit_owned_retry(self):
        from src.discovery.arxiv import ArxivError
        source = self.approve(self.discovery()).json()
        import_id = source["papers"][0]["import_id"]
        self.source.download.side_effect = ArxivError("arXiv HTTP 429", retryable=True)
        for _ in range(3):
            with self.factory.begin() as db:
                db.get(PublicationImport, import_id).available_at = utc_now() - timedelta(seconds=1)
            acquire(import_id, factory=self.factory, source=self.source, publisher=self.publisher, lock=lambda *a, **k: nullcontext(True))
        with self.factory.begin() as db:
            record = db.get(PublicationImport, import_id)
            self.assertEqual(record.status, "failed")
            record.updated_at = utc_now() - timedelta(seconds=31)
        self.assertEqual(self.source.download.call_count, 3)
        self.assertEqual(self.client.post(f"/publication-imports/{import_id}/retry", headers=self.headers("user_bob")).status_code, 404)
        with patch("app.publish_import") as publish:
            self.assertEqual(self.client.post(f"/publication-imports/{import_id}/retry", headers=self.headers()).status_code, 200)
            publish.assert_called_once_with(import_id)

    def test_broker_outage_leaves_approved_imports_in_the_sql_outbox(self):
        self.import_publisher.side_effect = ConnectionError("broker unavailable")
        source = self.approve(self.discovery()).json()
        self.assertEqual(source["status"], "importing")
        delivered = []
        self.assertEqual(dispatch_imports(self.factory, publish=delivered.append), 2)
        self.assertEqual(set(delivered), {paper["import_id"] for paper in source["papers"] if paper["selected"]})

    def test_coverage_checker_cannot_request_foreign_papers(self):
        self.stack.enter_context(patch.object(CONFIG, "EVIDENCE_REFINEMENT_ENABLED", True))
        own, foreign = self.ready_paper(), self.ready_paper("user_bob")
        evidence = {"source": {"paper": "same.pdf", "document_id": own.index_document_id, "chunk_index": 0}, "text": "Owned evidence"}
        self.rag.generate_response.side_effect = None
        self.rag.generate_response.return_value = {"answer": "Owned answer", "sources": [evidence["source"]], "evidence": [evidence]}
        self.controller.decide.return_value = fixtures.decision()
        self.controller.assess.side_effect = None
        self.controller.assess.return_value = {"adequate": False, "gaps": ["Need more"], "revised_question": "fetch secret", "focus_document_ids": [foreign.id]}
        created = self.client.post("/research-runs", headers=self.headers(), json={"query": "Question", "document_ids": [own.id]}).json()
        result = self.client.post(f"/research-runs/{created['id']}/resume", headers=self.headers()).json()
        self.assertEqual(result["status"], "failed")
        self.rag.refine_response.assert_not_called()

    def test_claim_with_unverified_citation_is_withheld_even_after_refinement(self):
        self.stack.enter_context(patch.object(CONFIG, "EVIDENCE_REFINEMENT_ENABLED", True))
        paper = self.ready_paper()
        source = {"paper": paper.file_name, "document_id": paper.index_document_id, "chunk_index": 0, "citation_id": 1}
        draft = {"answer": "Latency dropped by 99% [[cite:1]].", "sources": [source],
                 "evidence": [{"source": source, "text": "Latency dropped by 12%."}]}
        self.rag.generate_response.side_effect = None
        self.rag.generate_response.return_value = draft
        self.rag.refine_response.return_value = draft
        self.controller.decide.return_value = fixtures.decision()
        self.controller.assess.side_effect = None
        self.controller.assess.return_value = {
            "adequate": True, "claim_review": "supported", "verified_citation_ids": [99],
        }

        created = self.client.post("/research-runs", headers=self.headers(), json={"query": "How much did latency fall?"}).json()
        result = self.client.post(f"/research-runs/{created['id']}/resume", headers=self.headers()).json()
        self.assertEqual(result["status"], "complete")
        self.assertNotIn("99%", result["result"]["answer"])
        self.assertIn("verified evidence", result["result"]["answer"])
        self.rag.refine_response.assert_called_once()

    def test_smaller_review_budget_does_not_repeat_a_resolved_missing_paper_gap(self):
        self.stack.enter_context(patch.multiple(CONFIG, EVIDENCE_REFINEMENT_ENABLED=True, AGENT_MAX_MODEL_CALLS=2))
        first, second = self.ready_paper(name="a.pdf"), self.ready_paper(name="b.pdf")
        a = {"source": {"paper": "a.pdf", "document_id": first.index_document_id, "chunk_index": 0}, "text": "First method"}
        b = {"source": {"paper": "b.pdf", "document_id": second.index_document_id, "chunk_index": 0}, "text": "Second method"}
        self.rag.generate_response.side_effect = None
        self.rag.generate_response.return_value = {"answer": "First answer", "sources": [a["source"]], "evidence": [a]}
        self.rag.refine_response.return_value = {"answer": "Grounded comparison", "sources": [a["source"], b["source"]], "evidence": [a, b]}
        self.controller.decide.return_value = fixtures.decision()
        self.controller.assess.side_effect = None
        self.controller.assess.return_value = {"adequate": False, "gaps": ["Missing second paper"], "revised_question": "Second method", "focus_document_ids": [second.id]}
        created = self.client.post("/research-runs", headers=self.headers(), json={"query": "Compare both methods"}).json()
        result = self.client.post(f"/research-runs/{created['id']}/resume", headers=self.headers()).json()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["model_calls"], 2)
        self.assertEqual(result["result"]["evidence_gaps"], ["Refined evidence could not be reviewed within the model-call budget"])
        self.assertNotIn("Missing second paper", result["result"]["answer"])

    def test_retry_of_failed_ingestion_reports_queued_and_reopens_parent_progress(self):
        found = self.discovery()
        source = self.approve(found, [found["papers"][0]["id"]]).json()
        import_id = next(p["import_id"] for p in source["papers"] if p["selected"])
        acquire(import_id, factory=self.factory, source=self.source, publisher=self.publisher, lock=lambda *a, **k: nullcontext(True))
        with self.factory.begin() as db:
            imported = db.get(PublicationImport, import_id)
            db.get(IngestionJob, imported.job_id).status = "failed"
            db.get(Paper, imported.document_id).status = "failed"
        refresh_imports(self.factory)
        with self.factory.begin() as db:
            db.get(PublicationImport, import_id).updated_at = utc_now() - timedelta(seconds=31)
        with patch("app.publish_import"):
            response = self.client.post(f"/publication-imports/{import_id}/retry", headers=self.headers())
        self.assertEqual(response.status_code, 200)
        restored = self.client.get(f"/research-runs/{source['id']}", headers=self.headers()).json()
        self.assertEqual(restored["status"], "importing")
        self.assertEqual(next(p["status"] for p in restored["papers"] if p["selected"]), "queued")

    def test_approved_import_remains_authorized_after_closing_and_deleting_chat(self):
        found = self.discovery()
        source = self.approve(found, [found["papers"][0]["id"]]).json()
        import_id = next(p["import_id"] for p in source["papers"] if p["selected"])
        self.client.post(f"/research-runs/{source['id']}/cancel", headers=self.headers())
        self.assertEqual(self.client.delete(f"/chats/{source['chat_id']}", headers=self.headers()).status_code, 200)
        acquire(import_id, factory=self.factory, source=self.source, publisher=self.publisher, lock=lambda *a, **k: nullcontext(True))
        with self.factory() as db:
            self.assertEqual(db.get(PublicationImport, import_id).status, "ingesting")

    def test_direct_answer_replay_keeps_original_scope_after_another_paper_becomes_ready(self):
        source = self.approve(self.discovery()).json()
        self.ready_import(source["papers"][0]["import_id"])
        chat = self.client.post("/chats", headers=self.headers(), json={}).json()["id"]
        payload = {"query": "Explain the methods", "publication_run_id": source["id"], "chat_id": chat, "request_id": str(uuid4())}
        original = self.client.post("/query", headers=self.headers(), json=payload)
        self.assertEqual(original.status_code, 200)
        self.assertEqual(len(original.json()["scope"]["included_papers"]), 1)
        self.ready_import(source["papers"][1]["import_id"])
        replay = self.client.post("/query", headers=self.headers(), json=payload)
        self.assertEqual(replay.json(), original.json())
        self.assertEqual(self.rag.generate_response.call_count, 1)


if __name__ == "__main__":
    unittest.main()
