"""Opt-in real PostgreSQL graph persistence and invocation-race checks."""

from concurrent.futures import ThreadPoolExecutor
import os
from threading import Event
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy import delete, select
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app import QueryRequest
from src.agent.checkpoints import postgres_checkpointer
from src.agent.service import ResearchService
from src.core.config import CONFIG
from src.core.database import database_engine
from src.workers.jobs import ensure_user
from src.core.models import Chat, Message, Paper, ResearchRun, ResearchToolCall, User
import test_phase3 as fixtures

TEST_URL = os.environ.get("PHASE2_TEST_DATABASE_URL", "")


@unittest.skipUnless(TEST_URL, "Set PHASE2_TEST_DATABASE_URL to the isolated migrated PostgreSQL fixture")
class ResearchPostgresTests(unittest.TestCase):
    """Use actual PostgreSQL saver/locks, with synthetic model and answer outputs."""

    @classmethod
    def setUpClass(cls):
        if make_url(TEST_URL).database != "openpaper_phase2_test":
            raise RuntimeError("Refusing research checks outside the isolated fixture database")
        cls.engine = database_engine(TEST_URL)
        cls.factory = sessionmaker(cls.engine, expire_on_commit=False)

    @classmethod
    def tearDownClass(cls):
        """Release pooled connections before the temporary database is stopped."""
        cls.engine.dispose()

    def setUp(self):
        self.settings = patch.multiple(
            CONFIG, DATABASE_URL=TEST_URL, AGENT_ENABLED=True, AGENT_PROVIDER="GEMINI",
            GEMINI_API_KEY="synthetic-key", EVIDENCE_REFINEMENT_ENABLED=False,
        )
        self.settings.start()
        self.addCleanup(self.settings.stop)
        self.owner = "user_phase3_" + uuid4().hex
        self.controller, self.rag = Mock(), Mock()
        self.controller.decide.return_value = fixtures.decision()
        self.rag.generate_response.return_value = {"answer": "Fixture-grounded answer", "sources": []}
        self.service = ResearchService(self.factory, self.rag, controller=self.controller)
        with self.factory() as db:
            ensure_user(db, self.owner)
            self.paper = Paper(owner_id=self.owner, file_name="fixture.pdf", source_sha256=uuid4().hex,
                index_document_id=uuid4().hex, collection=CONFIG.QDRANT_COLLECTION, status="ready", expected_chunks=1, ingestion_profile="fixture")
            db.add(self.paper)
            db.commit()
        self.addCleanup(self.cleanup)

    def create(self):
        return self.service.create(self.owner, QueryRequest(query="What methods are used?"), [self.paper])

    def cleanup(self):
        """Delete only this test identity and its graph threads, never truncate stores."""
        with self.factory() as db:
            ids = db.scalars(select(ResearchRun.id).where(ResearchRun.owner_id == self.owner)).all()
            with postgres_checkpointer() as saver:
                for run_id in ids:
                    saver.delete_thread(run_id)
            chats = db.scalars(select(Chat.id).where(Chat.owner_id == self.owner)).all()
            db.execute(delete(ResearchToolCall).where(ResearchToolCall.run_id.in_(ids)))
            db.execute(delete(ResearchRun).where(ResearchRun.owner_id == self.owner))
            db.execute(delete(Message).where(Message.chat_id.in_(chats)))
            db.execute(delete(Chat).where(Chat.owner_id == self.owner))
            db.execute(delete(Paper).where(Paper.owner_id == self.owner))
            db.execute(delete(User).where(User.id == self.owner))
            db.commit()

    def test_restarted_service_replays_committed_tool_from_real_checkpoint(self):
        run = self.create()
        original = self.service.execute_tool

        def interrupt(*args):
            original(*args)
            raise SystemExit("process died after tool commit")

        with patch.object(self.service, "execute_tool", side_effect=interrupt):
            with self.assertRaises(SystemExit):
                self.service.advance(self.owner, run["id"])
        restarted = ResearchService(self.factory, self.rag, controller=self.controller)
        result = restarted.advance(self.owner, run["id"])
        self.assertEqual(result["status"], "complete")
        self.assertEqual((self.controller.decide.call_count, self.rag.generate_response.call_count), (1, 1))
        self.assertEqual(restarted.advance(self.owner, run["id"])["status"], "complete")
        with self.factory() as db:
            messages = db.scalars(select(Message).where(Message.chat_id == run["chat_id"])).all()
            self.assertEqual(len(messages), 2)

    def test_concurrent_resume_is_excluded_and_cancel_wins_after_model_call(self):
        run = self.create()
        entered, released = Event(), Event()

        def waiting_decision(*args, **kwargs):
            entered.set()
            if not released.wait(10):
                raise RuntimeError("test did not release its fixture")
            return fixtures.decision()

        self.controller.decide.side_effect = waiting_decision
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(self.service.advance, self.owner, run["id"])
            try:
                self.assertTrue(entered.wait(5))
                with self.assertRaises(HTTPException) as blocked:
                    self.service.advance(self.owner, run["id"])
                self.assertEqual(blocked.exception.status_code, 409)
                cancelled = self.service.cancel(self.owner, run["id"])
                self.assertTrue(cancelled["cancel_requested"])
                self.assertEqual(cancelled["status"], "running")
            finally:
                released.set()
            result = future.result(timeout=10)
        self.assertEqual(result["status"], "cancelled")
        self.rag.generate_response.assert_not_called()

    def test_foreign_identity_cannot_resume_a_known_checkpoint_thread(self):
        run = self.create()
        self.service.advance(self.owner, run["id"])
        with self.assertRaises(HTTPException) as denied:
            self.service.advance("user_someone_else", run["id"])
        self.assertEqual(denied.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()
