"""Offline identity, ownership, persistence and queue-recovery regression tests."""

import asyncio
from contextlib import ExitStack, nullcontext
from datetime import datetime, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
import jwt
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import CHAT_STREAM_TYPE, chat_stream, create_app
from src.core.config import CONFIG
from src.core.database import Base
from src.workers.jobs import dispatch_pending, ensure_user
from src.core.models import Chat, IngestionJob, Message, Paper, utc_now


class ChatStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_delta_is_delivered_before_generation_completes(self):
        finish = Event()

        def work(on_delta, _on_sources):
            on_delta("First words")
            if not finish.wait(timeout=5):
                raise RuntimeError("The first chunk was buffered")
            return {"answer": "First words"}

        events = chat_stream(work).body_iterator
        try:
            delta = json.loads(await asyncio.wait_for(anext(events), timeout=3))
            self.assertEqual(delta, {"type": "delta", "stage": "answer", "text": "First words"})
        finally:
            finish.set()
        complete = json.loads(await asyncio.wait_for(anext(events), timeout=3))
        self.assertEqual(complete, {"type": "complete", "result": {"answer": "First words"}})
        with self.assertRaises(StopAsyncIteration):
            await anext(events)


class Phase2Tests(unittest.TestCase):
    """Exercise actual signed JWT verification and HTTP boundaries for two owners."""

    @classmethod
    def setUpClass(cls):
        cls.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        cls.public_key = cls.key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.stack.enter_context(patch.multiple(CONFIG,
            CLERK_ISSUER="https://openpaper-test.clerk.accounts.dev", CLERK_JWT_KEY=self.public_key,
            CLERK_AUTHORIZED_PARTIES="https://openpaper.test", CLERK_AUDIENCE=None,
            UPLOAD_DIR=self.root / "uploads", PROCESSED_DIR=self.root / "processed",
        ))
        self.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        self.addCleanup(self.engine.dispose)
        Base.metadata.create_all(self.engine)
        self.factory = sessionmaker(self.engine, expire_on_commit=False)
        self.index = Mock(collection_name=CONFIG.QDRANT_COLLECTION)
        self.publisher = Mock()
        self.rag = Mock()
        self.rag.generate_response.side_effect = self.answer
        self.application = create_app(factory=self.factory, services={"index": self.index, "rag": self.rag}, publisher=self.publisher)
        self.client = self.stack.enter_context(TestClient(self.application))

    def answer(self, **kwargs):
        """Echo only authorized scope so HTTP tests can detect accidental widening."""
        return {"answer": "Grounded answer", "sources": [{"paper": "same.pdf", "document_id": value, "page_start": 1} for value in kwargs["document_ids"]]}

    def test_chat_load_adds_titles_to_previously_saved_citations(self):
        paper = self.ready_paper(name="older-file.pdf")
        response = self.client.post("/query", headers=self.headers(), json={"query": "Question", "document_ids": [paper.id]})
        self.assertEqual(response.status_code, 200, response.text)
        prior_source = response.json()["sources"][0]
        self.assertNotIn("paper_title", prior_source)
        with self.factory.begin() as db:
            db.get(Paper, paper.id).bibliographic_metadata = {"title": "Resolved research title"}
        chat_id = response.json()["chat_id"]
        saved = self.client.get(f"/chats/{chat_id}", headers=self.headers()).json()["messages"][-1]
        self.assertEqual(saved["sources"], [{**prior_source, "paper_title": "Resolved research title"}])

    def token(self, user="user_alice", **changes):
        now = utc_now()
        claims = {"sub": user, "sid": "sess_test", "iss": CONFIG.CLERK_ISSUER,
                  "azp": "https://openpaper.test", "iat": now, "nbf": now - timedelta(seconds=1), "exp": now + timedelta(minutes=5)}
        claims.update(changes)
        return jwt.encode(claims, self.key, algorithm="RS256", headers={"kid": "test"})

    def headers(self, user="user_alice"):
        return {"Authorization": f"Bearer {self.token(user)}"}

    def upload(self, user="user_alice", content=b"%PDF-test-private-content", name="same.pdf", force=False):
        return self.client.post(f"/documents/upload?force={str(force).lower()}", headers=self.headers(user), files={"file": (name, content, "application/pdf")})

    def ready_paper(self, user="user_alice", name="same.pdf"):
        with self.factory() as db:
            ensure_user(db, user)
            paper = Paper(owner_id=user, file_name=name, source_sha256=uuid4().hex,
                          index_document_id=uuid4().hex, collection=CONFIG.QDRANT_COLLECTION,
                          status="ready", expected_chunks=2, ingestion_profile="profile")
            db.add(paper)
            db.commit()
            return paper

    def test_protected_routes_reject_anonymous_and_spoofed_identity_headers(self):
        for route in ("/documents", "/chats", "/ingestion-jobs", f"/chats/{uuid4()}"):
            self.assertEqual(self.client.get(route, headers={"X-User-ID": "user_alice"}).status_code, 401)
        self.assertEqual(self.client.post("/query", json={"query": "hello"}).status_code, 401)
        self.assertEqual(self.client.delete(f"/documents/{uuid4()}").status_code, 401)

    def test_expired_foreign_issuer_wrong_party_and_missing_session_fail(self):
        cases = [{"exp": utc_now() - timedelta(minutes=1)}, {"iss": "https://foreign.test"}, {"azp": "https://evil.test"}, {"sid": None}, {"sts": "pending"}]
        for changes in cases:
            with self.subTest(changes=changes):
                response = self.client.get("/documents", headers={"Authorization": f"Bearer {self.token(**changes)}"})
                self.assertEqual(response.status_code, 401)

    def test_missing_clerk_configuration_never_enables_anonymous_access(self):
        token = self.token()
        with patch.object(CONFIG, "CLERK_ISSUER", ""):
            self.assertEqual(self.client.get("/documents", headers={"Authorization": f"Bearer {token}"}).status_code, 503)

    def test_identical_uploads_have_owner_specific_namespaces_and_private_jobs(self):
        alice, bob = self.upload().json(), self.upload("user_bob").json()
        self.assertNotEqual(alice["document_id"], bob["document_id"])
        with self.factory() as db:
            a, b = db.get(Paper, alice["document_id"]), db.get(Paper, bob["document_id"])
            self.assertEqual(a.source_sha256, b.source_sha256)
            self.assertNotEqual(a.index_document_id, b.index_document_id)
        self.assertEqual(self.client.get(f"/ingestion-jobs/{alice['job_id']}", headers=self.headers("user_bob")).status_code, 404)
        self.assertEqual(len(self.client.get("/documents", headers=self.headers()).json()["documents"]), 1)

    def test_library_preview_routes_keep_uploaded_papers_private(self):
        content = b"%PDF-preview-test"
        paper_id = self.upload(content=content).json()["document_id"]
        pdf_url = f"/documents/{paper_id}/pdf"
        references_url = f"/paper-library/{paper_id}/references"
        self.assertEqual(self.client.get(pdf_url).status_code, 401)
        self.assertEqual(self.client.get(pdf_url, headers=self.headers("user_bob")).status_code, 404)
        self.assertEqual(self.client.get(references_url, headers=self.headers("user_bob")).status_code, 404)
        response = self.client.get(pdf_url, headers=self.headers())
        self.assertEqual(response.content, content)
        self.assertEqual(response.headers["content-type"], "application/pdf")
        self.assertEqual(response.headers["cache-control"], "private, no-store")
        self.assertEqual(self.client.get(references_url, headers=self.headers()).json(), {"references": None})

    def test_fill_metadata_updates_owned_paper_saved_copy_and_detail_without_overwriting(self):
        paper = self.ready_paper(name="Paper about research.pdf")
        headers = self.headers()
        with self.factory.begin() as db:
            db.get(Paper, paper.id).bibliographic_metadata = {"citation_count": 0, "citation_source": "OpenAlex"}
        saved = self.client.put(f"/paper-library/{paper.id}/bookmark", headers=headers).json()["id"]
        path = f"/paper-library/{paper.id}/metadata"
        match = {"title": "Paper about research", "publisher": "Example Press", "year": 2024,
                 "citation_count": 37, "citation_source": "Crossref", "metadata_sources": ["Crossref"]}
        with patch("app.lookup_metadata", return_value=match) as lookup:
            self.assertEqual(self.client.post(path, headers=self.headers("user_bob")).status_code, 404)
            lookup.assert_not_called()
            self.assertEqual(self.client.post(path, headers=headers).json(), {"status": "updated"})
            self.assertEqual(self.client.post(path, headers=headers).json(), {"status": "unchanged"})
        library = self.client.get("/paper-library", headers=headers).json()
        cards = [library["papers"][0], library["saved"][0],
                 self.client.get(f"/paper-library/{saved}", headers=headers).json()]
        for card in cards:
            self.assertEqual((card["title"], card["year"], card["publisher"]), ("Paper about research", 2024, "Example Press"))
            self.assertEqual((card["citation_count"], card["citation_source"]), (0, "OpenAlex"))

    def test_fill_metadata_reports_no_match_without_storing_fields(self):
        paper = self.ready_paper()
        with patch("app.lookup_metadata", return_value={}):
            response = self.client.post(f"/paper-library/{paper.id}/metadata", headers=self.headers())
        self.assertEqual(response.json(), {"status": "no_match"})
        with self.factory() as db:
            self.assertIsNone(db.get(Paper, paper.id).bibliographic_metadata)

    def test_library_detail_and_bookmarks_are_owned_and_removing_save_keeps_pdf(self):
        paper_id = self.upload().json()["document_id"]
        detail_url = f"/paper-library/{paper_id}"
        bookmark_url = f"{detail_url}/bookmark"
        headers = self.headers()
        foreign = self.headers("user_bob")
        self.assertEqual(self.client.get(detail_url, headers=foreign).status_code, 404)
        self.assertEqual(self.client.put(bookmark_url, headers=foreign).status_code, 404)
        self.assertEqual(self.client.get(detail_url, headers=headers).json()["document_id"], paper_id)
        bookmark_id = self.client.put(bookmark_url, headers=headers).json()["id"]
        self.assertEqual(self.client.put(bookmark_url, headers=headers).json()["id"], bookmark_id)
        library = self.client.get("/paper-library", headers=headers).json()
        self.assertEqual(library["papers"][0]["bookmark_id"], bookmark_id)
        self.assertEqual(len(library["saved"]), 1)
        self.assertEqual(library["saved"][0]["document_id"], paper_id)
        self.assertEqual(self.client.get(f"/paper-library/{bookmark_id}", headers=headers).json()["document_id"], paper_id)
        self.assertEqual(self.client.delete(f"/paper-library/bookmarks/{bookmark_id}", headers=headers).status_code, 200)
        self.assertEqual(self.client.get("/paper-library", headers=headers).json()["saved"], [])
        self.assertEqual(self.client.get(f"/documents/{paper_id}/pdf", headers=headers).status_code, 200)

    def test_duplicate_upload_reuses_job_and_removes_unused_staged_file(self):
        first, second = self.upload().json(), self.upload().json()
        self.assertEqual(first["job_id"], second["job_id"])
        self.assertEqual(len(list(CONFIG.UPLOAD_DIR.rglob("*.pdf"))), 1)
        self.assertEqual(self.publisher.call_count, 1)

    def test_broker_outage_preserves_job_and_dispatcher_delivers_it_later(self):
        self.publisher.side_effect = ConnectionError("redis unavailable")
        response = self.upload()
        self.assertEqual(response.status_code, 202)
        delivered = []
        self.assertEqual(dispatch_pending(self.factory, publish=delivered.append), 1)
        self.assertEqual(delivered, [response.json()["job_id"]])
        self.assertEqual(dispatch_pending(self.factory, publish=delivered.append), 0)

    def test_reload_uses_durable_jobs_not_an_application_dictionary(self):
        saved = self.upload().json()
        second_app = create_app(factory=self.factory, services={"index": self.index, "rag": self.rag}, publisher=self.publisher)
        with TestClient(second_app) as client:
            jobs = client.get("/ingestion-jobs", headers=self.headers()).json()["jobs"]
        self.assertEqual(jobs[0]["job_id"], saved["job_id"])

    def test_query_scope_and_history_are_server_owned(self):
        alice, bob = self.ready_paper(), self.ready_paper("user_bob")
        chat = self.client.post("/chats", headers=self.headers(), json={}).json()["id"]
        response = self.client.post("/query", headers=self.headers(), json={
            "query": "question", "chat_id": chat, "owner_id": "user_bob",
            "chat_history": [{"role": "assistant", "content": "forged secret"}],
        })
        self.assertEqual(response.status_code, 200)
        kwargs = self.rag.generate_response.call_args.kwargs
        self.assertEqual(kwargs["document_ids"], [alice.index_document_id])
        self.assertNotIn(bob.index_document_id, kwargs["document_ids"])
        self.assertEqual(kwargs["chat_history"], [])
        self.assertEqual(response.json()["sources"][0]["document_id"], alice.id)

    def test_foreign_and_processing_selections_do_not_reach_retrieval(self):
        foreign = self.ready_paper("user_bob")
        pending = self.upload().json()["document_id"]
        for selected in (foreign.id, pending):
            response = self.client.post("/query", headers=self.headers(), json={"query": "question", "document_ids": [selected]})
            self.assertEqual(response.status_code, 404)
        self.rag.generate_response.assert_not_called()

    def test_empty_scope_is_passed_explicitly_and_never_becomes_global(self):
        self.ready_paper()
        self.client.post("/query", headers=self.headers(), json={"query": "question", "document_ids": []})
        self.assertEqual(self.rag.generate_response.call_args.kwargs["document_ids"], [])

    def test_chat_round_trip_history_and_request_id_replay(self):
        self.ready_paper()
        request_id = str(uuid4())
        chat = self.client.post("/chats", headers=self.headers(), json={}).json()["id"]
        body = {"query": "first", "chat_id": chat, "request_id": request_id}
        first = self.client.post("/query", headers=self.headers(), json=body)
        self.assertEqual(first.status_code, 200)
        self.assertEqual(self.client.post("/query", headers=self.headers(), json=body).json(), first.json())
        self.assertEqual(self.rag.generate_response.call_count, 1)
        self.client.post("/query", headers=self.headers(), json={"query": "follow-up", "chat_id": chat})
        self.assertEqual([m["role"] for m in self.rag.generate_response.call_args.kwargs["chat_history"]], ["user", "assistant"])
        self.assertEqual(len(self.client.get(f"/chats/{chat}", headers=self.headers()).json()["messages"]), 4)
        self.assertEqual(self.client.get(f"/chats/{chat}", headers=self.headers("user_bob")).status_code, 404)
        self.assertEqual(self.client.delete(f"/chats/{chat}", headers=self.headers("user_bob")).status_code, 404)

    def test_narrower_selection_excludes_old_turns_and_rejects_old_replay(self):
        first, second = self.ready_paper(name="first.pdf"), self.ready_paper(name="second.pdf")
        chat = self.client.post("/chats", headers=self.headers(), json={}).json()["id"]
        original = {"query": "What did the first paper find?", "chat_id": chat, "request_id": str(uuid4()),
                    "document_ids": [first.id]}
        self.assertEqual(self.client.post("/query", headers=self.headers(), json=original).status_code, 200)
        narrowed = {**original, "document_ids": [second.id]}
        self.assertEqual(self.client.post("/query", headers=self.headers(), json=narrowed).status_code, 409)
        self.assertEqual(self.client.post("/query", headers=self.headers(), json={**narrowed, "request_id": str(uuid4())}).status_code, 200)
        self.assertEqual(self.rag.generate_response.call_args.kwargs["chat_history"], [])
        saved = self.client.get(f"/chats/{chat}", headers=self.headers())
        self.assertNotIn(first.index_document_id, saved.text)

    def test_out_of_scope_stream_sources_are_rejected_before_any_delta(self):
        own, other = self.ready_paper(), self.ready_paper("user_bob")
        def answer(on_delta, on_sources, **_):
            on_sources([{"document_id": other.index_document_id, "snippet": "Other evidence"}])
            on_delta("Other answer")

        self.rag.generate_response.side_effect = answer
        headers = {**self.headers(), "Accept": CHAT_STREAM_TYPE}
        with self.assertLogs("app", level="ERROR"):
            response = self.client.post("/query", headers=headers, json={"query": "Question", "document_ids": [own.id]})
        self.assertEqual([json.loads(line)["type"] for line in response.text.splitlines()], ["error"])
        self.assertNotIn("Other evidence", response.text)

    def test_chat_metadata_is_owned_and_preserves_an_explicit_title(self):
        headers = self.headers()
        created = self.client.post("/chats", headers=headers, json={"title": "Original title"}).json()
        path = f"/chats/{created['id']}"
        self.assertFalse(created["starred"])
        self.assertEqual(self.client.patch(path, headers=self.headers("user_bob"), json={"starred": True}).status_code, 404)
        self.assertEqual(self.client.patch(path, headers=headers, json={"title": "   "}).status_code, 422)

        updated = self.client.patch(path, headers=headers, json={"title": "  New chat  ", "starred": True})
        self.assertEqual(updated.status_code, 200, updated.text)
        self.assertEqual(updated.json()["title"], "New chat")
        self.assertTrue(updated.json()["starred"])

        self.assertEqual(self.client.post("/query", headers=headers, json={"chat_id": created["id"], "query": "First question"}).status_code, 200)
        listed = self.client.get("/chats", headers=headers).json()["chats"][0]
        self.assertEqual(listed["title"], "New chat")
        self.assertTrue(listed["starred"])
        self.assertFalse(self.client.patch(path, headers=headers, json={"starred": False}).json()["starred"])
        self.assertEqual(self.client.delete(path, headers=headers).status_code, 200)
        self.assertEqual(self.client.get(path, headers=headers).status_code, 404)

    def test_streamed_query_saves_public_sources_and_replays_without_generation(self):
        paper = self.ready_paper()
        chat_id = self.client.post("/chats", headers=self.headers(), json={}).json()["id"]
        body = {"query": "Question", "chat_id": chat_id, "request_id": str(uuid4()), "document_ids": [paper.id]}
        headers = {**self.headers(), "Accept": CHAT_STREAM_TYPE}

        def answer(on_delta, on_sources, **options):
            result = self.answer(**options)
            result["sources"][0].update(citation_id=1, snippet="A sentence from the authorized passage.")
            on_sources(result["sources"])
            on_delta("Grounded ")
            on_delta("answer")
            return result

        self.rag.generate_response.side_effect = answer
        response = self.client.post("/query", headers=headers, json=body)
        self.assertEqual(response.headers["content-type"], CHAT_STREAM_TYPE)
        sources, first, second, complete = map(json.loads, response.text.splitlines())
        self.assertEqual(sources, {"type": "sources", "sources": complete["result"]["sources"]})
        self.assertEqual([first["text"], second["text"]], ["Grounded ", "answer"])
        self.assertEqual(complete["type"], "complete")
        self.assertEqual(complete["result"]["sources"][0]["document_id"], paper.id)
        self.assertEqual(complete["result"]["sources"][0]["citation_id"], 1)

        saved = self.client.get(f"/chats/{chat_id}", headers=self.headers()).json()["messages"]
        self.assertEqual(saved[-1]["text"], complete["result"]["answer"])
        self.assertEqual(saved[-1]["sources"], complete["result"]["sources"])
        replay = self.client.post("/query", headers=headers, json=body)
        self.assertEqual(json.loads(replay.text), complete)

        foreign = self.client.post("/query", headers={**headers, **self.headers("user_bob")}, json=body)
        self.assertEqual(json.loads(foreign.text)["type"], "error")
        self.rag.generate_response.assert_called_once()

    def test_retrieval_failure_logs_the_stage_without_the_underlying_query(self):
        from src.retrieval.retriever import RetrievalError

        self.ready_paper()
        question = "private question fragment"
        error = RetrievalError("Retrieval failed during dense Qdrant search (TimeoutError)")
        error.__cause__ = TimeoutError(question)
        self.rag.generate_response.side_effect = error

        with self.assertLogs("app", level="WARNING") as logs:
            response = self.client.post("/query", headers=self.headers(), json={"query": question})

        self.assertEqual(response.status_code, 502)
        self.assertIn("dense Qdrant search", logs.output[0])
        self.assertNotIn(question, "\n".join(logs.output))

    def test_generation_failure_does_not_leave_a_permanent_pending_turn(self):
        self.ready_paper()
        chat = self.client.post("/chats", headers=self.headers(), json={}).json()["id"]
        self.rag.generate_response.side_effect = RuntimeError("provider unavailable")
        self.assertEqual(self.client.post("/query", headers=self.headers(), json={"query": "question", "chat_id": chat}).status_code, 502)
        with self.factory() as db:
            self.assertIsNone(db.get(Chat, chat).pending_request_id)
            self.assertEqual(db.scalar(select(Message)).status, "failed")

    def test_interrupted_provider_stream_releases_the_reserved_turn(self):
        chat = self.client.post("/chats", headers=self.headers(), json={}).json()["id"]
        paper = self.ready_paper()

        def interrupted(on_delta, on_sources, **_):
            on_sources([{"document_id": paper.index_document_id}])
            on_delta("Partial answer")
            raise RuntimeError("provider disconnected")

        self.rag.generate_response.side_effect = interrupted
        headers = {**self.headers(), "Accept": CHAT_STREAM_TYPE}
        with self.assertLogs("app", level="ERROR"):
            response = self.client.post("/query", headers=headers, json={"query": "Question", "chat_id": chat})
        events = [json.loads(line) for line in response.text.splitlines()]
        self.assertEqual([event["type"] for event in events], ["sources", "delta", "error"])
        with self.factory() as db:
            self.assertIsNone(db.get(Chat, chat).pending_request_id)
            self.assertEqual(db.scalar(select(Message)).status, "failed")

    def test_trash_and_restore_scope_by_owned_id_even_with_duplicate_filenames(self):
        own, foreign = self.ready_paper(), self.ready_paper("user_bob")
        headers = self.headers()
        self.assertEqual(self.client.delete(f"/documents/{foreign.id}", headers=headers).status_code, 404)
        saved = self.client.put(f"/paper-library/{own.id}/bookmark", headers=headers)
        self.assertEqual(saved.status_code, 200)
        self.assertEqual(self.client.delete(f"/documents/{own.id}", headers=headers).status_code, 200)
        self.index.delete_by_document_id.assert_not_called()
        self.assertEqual(self.client.get("/paper-library", headers=headers).json(), {"papers": [], "saved": []})
        rows = self.client.get("/paper-trash", headers=headers).json()["papers"]
        self.assertEqual([row["id"] for row in rows], [own.id])
        self.assertEqual(datetime.fromisoformat(rows[0]["expires_at"]) - datetime.fromisoformat(rows[0]["deleted_at"]), timedelta(days=30))
        self.assertEqual(self.client.get("/paper-trash", headers=self.headers("user_bob")).json()["papers"], [])
        self.assertEqual(self.client.post(f"/paper-trash/{own.id}/restore", headers=self.headers("user_bob")).status_code, 404)
        self.assertEqual(self.client.post(f"/paper-trash/{own.id}/restore", headers=headers).status_code, 200)
        library = self.client.get("/paper-library", headers=headers).json()
        self.assertEqual(library["papers"][0]["status"], "ready")
        self.assertEqual(library["saved"][0]["id"], saved.json()["id"])
        self.index.delete_by_document_id.assert_not_called()

    def test_upload_header_size_and_rate_limits(self):
        self.assertEqual(self.upload(content=b"not-pdf").status_code, 415)
        with patch.object(CONFIG, "MAX_UPLOAD_MB", 1):
            self.assertEqual(self.upload(content=b"%PDF-" + b"a" * 1024 * 1024).status_code, 413)
        self.assertEqual(list(CONFIG.UPLOAD_DIR.rglob("*.pdf")), [])
        with patch.object(CONFIG, "INGESTION_MAX_PENDING_PER_USER", 1):
            self.assertEqual(self.upload().status_code, 202)
            self.assertEqual(self.upload(content=b"%PDF-different").status_code, 429)

    def test_failed_permanent_deletion_is_not_restorable_and_retries(self):
        paper = self.ready_paper()
        self.assertEqual(self.client.delete(f"/documents/{paper.id}", headers=self.headers()).status_code, 200)
        self.index.delete_by_document_id.side_effect = ConnectionError("index unavailable")
        self.assertEqual(self.client.delete(f"/paper-trash/{paper.id}", headers=self.headers()).status_code, 503)
        with self.factory() as db:
            self.assertEqual(db.get(Paper, paper.id).status, "deleted")
        self.assertEqual(self.client.post(f"/paper-trash/{paper.id}/restore", headers=self.headers()).status_code, 409)
        response = self.client.post("/query", headers=self.headers(), json={"query": "question", "document_ids": [paper.id]})
        self.assertEqual(response.status_code, 404)
        self.index.delete_by_document_id.side_effect = None
        self.assertEqual(self.client.delete(f"/paper-trash/{paper.id}", headers=self.headers()).status_code, 200)
        with self.factory() as db:
            self.assertIsNone(db.get(Paper, paper.id))

    def test_expired_trash_cannot_restore_and_dispatcher_removes_pdf(self):
        from src.workers.trash import purge_expired

        job_data = self.upload().json()
        with self.factory.begin() as db:
            paper = db.get(Paper, job_data["document_id"])
            job = db.get(IngestionJob, job_data["job_id"])
            paper.status, job.status = "failed", "failed"
            path = CONFIG.UPLOAD_DIR / job.pdf_path
            index_document_id = paper.index_document_id
        paper_id = job_data["document_id"]
        self.assertEqual(self.client.delete(f"/documents/{paper_id}", headers=self.headers()).status_code, 200)
        self.assertTrue(path.is_file())
        self.assertEqual(self.upload().status_code, 409)
        with self.factory.begin() as db:
            db.get(Paper, paper_id).deleted_at = utc_now() - timedelta(days=30, seconds=1)
        self.assertEqual(self.client.post(f"/paper-trash/{paper_id}/restore", headers=self.headers()).status_code, 409)
        purge_expired(self.factory, self.index)
        self.index.delete_by_document_id.assert_called_once_with(index_document_id)
        self.assertFalse(path.exists())
        with self.factory() as db:
            self.assertIsNone(db.get(Paper, paper_id))
            self.assertIsNone(db.get(IngestionJob, job_data["job_id"]))

    def test_question_limit_is_per_identity_and_counts_model_attempts(self):
        with patch.object(CONFIG, "QUERY_LIMIT_PER_MINUTE", 1):
            self.assertEqual(self.client.post("/query", headers=self.headers(), json={"query": "first"}).status_code, 200)
            self.assertEqual(self.client.post("/query", headers=self.headers(), json={"query": "second"}).status_code, 429)
            self.assertEqual(self.client.post("/query", headers=self.headers("user_bob"), json={"query": "first"}).status_code, 200)

    def test_worker_readiness_redelivery_and_generation_isolation(self):
        from src.workers.worker import run_job
        saved = self.upload().json()
        with self.factory() as db:
            original_index = db.get(Paper, saved["document_id"]).index_document_id
        complete = {"complete": True, "indexed_chunks": 3, "profile_matches": True}
        index = Mock(collection_name=CONFIG.QDRANT_COLLECTION)
        index.document_index_status.side_effect = [None, complete]
        with patch("src.workers.worker.advisory_lock", return_value=nullcontext(True)), patch("src.indexing.ingestion.ingest_pdf_to_qdrant") as ingest:
            ingest.return_value.to_dict.return_value = {"chunks": 3, "status": "indexed"}
            run_job(saved["job_id"], factory=self.factory, services=(object(), object(), index))
            self.assertEqual(ingest.call_args.kwargs["owner_id"], "user_alice")
            self.assertEqual(ingest.call_args.kwargs["index_document_id"], original_index)
            run_job(saved["job_id"], factory=self.factory, services=(object(), object(), index))
            self.assertEqual(ingest.call_count, 1)
        with self.factory() as db:
            self.assertEqual(db.get(Paper, saved["document_id"]).status, "ready")
        rebuilt = self.upload(force=True).json()
        with self.factory() as db:
            self.assertNotEqual(db.get(IngestionJob, rebuilt["job_id"]).index_document_id, original_index)

    def test_worker_finishes_from_verified_vectors_after_a_crash(self):
        from src.workers.worker import run_job
        saved = self.upload().json()
        with self.factory.begin() as db:
            job = db.get(IngestionJob, saved["job_id"])
            job.status, job.attempts = "processing", 1
        index = Mock(collection_name=CONFIG.QDRANT_COLLECTION)
        index.document_index_status.return_value = {"complete": True, "indexed_chunks": 3}
        with patch("src.workers.worker.advisory_lock", return_value=nullcontext(True)), patch("src.indexing.ingestion.ingest_pdf_to_qdrant") as ingest:
            run_job(saved["job_id"], factory=self.factory, services=(object(), object(), index))
            ingest.assert_not_called()
        with self.factory() as db:
            self.assertEqual(db.get(IngestionJob, saved["job_id"]).status, "complete")

    def test_partial_vectors_never_mark_a_paper_ready(self):
        from src.workers.worker import run_job
        saved = self.upload().json()
        index = Mock(collection_name=CONFIG.QDRANT_COLLECTION)
        index.document_index_status.side_effect = [None, {"complete": False, "indexed_chunks": 1}]
        with patch("src.workers.worker.advisory_lock", return_value=nullcontext(True)), patch("src.indexing.ingestion.ingest_pdf_to_qdrant") as ingest:
            ingest.return_value.to_dict.return_value = {"chunks": 3, "status": "indexed"}
            run_job(saved["job_id"], factory=self.factory, services=(object(), object(), index))
        with self.factory() as db:
            self.assertEqual(db.get(Paper, saved["document_id"]).status, "failed")
            self.assertNotEqual(db.get(IngestionJob, saved["job_id"]).progress, 100)


if __name__ == "__main__":
    unittest.main()
