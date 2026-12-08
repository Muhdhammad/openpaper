"""Opt-in PostgreSQL selection-interrupt, approval and acquisition replay checks."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import json
import unittest

from sqlalchemy import delete, select

from app import QueryRequest
from src.workers.acquisition import acquire
from src.agent.service import ResearchService
from src.core.config import CONFIG
from src.core.models import IngestionJob, PublicationCandidate, PublicationImport, ResearchRun
import test_phase3 as decisions
import test_phase3_postgres as base
import test_phase4 as publications


@unittest.skipUnless(base.TEST_URL, "Set PHASE2_TEST_DATABASE_URL to the migrated isolated database")
class PublicationPostgresTests(unittest.TestCase):
    """Use real SQL transactions, locks and LangGraph saver with fixture transport."""

    setUpClass = classmethod(base.ResearchPostgresTests.setUpClass.__func__)
    tearDownClass = classmethod(base.ResearchPostgresTests.tearDownClass.__func__)

    def setUp(self):
        base.ResearchPostgresTests.setUp(self)
        self.flags = patch.multiple(CONFIG, ARXIV_DISCOVERY_ENABLED=True, ARXIV_IMPORT_ENABLED=True)
        self.flags.start()
        self.addCleanup(self.flags.stop)
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.uploads = patch.object(CONFIG, "UPLOAD_DIR", Path(self.directory.name))
        self.uploads.start()
        self.addCleanup(self.uploads.stop)
        self.source, self.publisher = Mock(), Mock()
        self.source.search.return_value = [publications.metadata()]
        self.source.download.side_effect = publications.PublicationFlowTests.download
        self.controller.decide.return_value = decisions.decision("search_papers", {"keywords": ["AI agents"]})
        self.controller.assess.side_effect = lambda prompt, *a, **k: {"adequate": True, "relevant_ids": [item["id"] for item in json.loads(prompt)["results"]], "gaps": [], "revised_keywords": []}
        self.service = self.fresh()

    def fresh(self):
        return ResearchService(self.factory, self.rag, controller=self.controller, source=self.source, import_publisher=self.publisher)

    def discovery(self):
        run = self.service.create(self.owner, QueryRequest(query="Find papers on AI agents between 2020-26", workflow="discover"), [])
        return self.service.advance(self.owner, run["id"])

    def cleanup(self):
        """Remove only this identity's candidate/import links before base cleanup."""
        with self.factory.begin() as db:
            ids = db.scalars(select(ResearchRun.id).where(ResearchRun.owner_id == self.owner)).all()
            db.execute(delete(PublicationCandidate).where(PublicationCandidate.run_id.in_(ids)))
            db.execute(delete(PublicationImport).where(PublicationImport.owner_id == self.owner))
        # The base fixture also clears owned documents; clear only our jobs first.
        with self.factory.begin() as db:
            db.execute(delete(IngestionJob).where(IngestionJob.owner_id == self.owner))
        base.ResearchPostgresTests.cleanup(self)

    def test_saved_selection_interrupt_resumes_after_new_service_and_replay(self):
        run = self.discovery()
        self.assertEqual(run["status"], "awaiting_selection")
        restarted = self.fresh()
        selected = [run["papers"][0]["id"]]
        approved = restarted.approve(self.owner, run["id"], selected)
        self.assertEqual(approved["status"], "importing")
        restarted.approve(self.owner, run["id"], selected)
        with self.factory() as db:
            imports = db.scalars(select(PublicationImport).where(PublicationImport.owner_id == self.owner)).all()
            self.assertEqual(len(imports), 1)
            self.assertIsNotNone(imports[0].approved_at)
        self.source.download.assert_not_called()

    def test_concurrent_approvals_in_separate_runs_share_one_owned_version(self):
        first, second = self.discovery(), self.discovery()
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(self.fresh().approve, self.owner, run["id"], [run["papers"][0]["id"]]) for run in (first, second)]
            self.assertTrue(all(future.result(timeout=10)["status"] == "importing" for future in futures))
        with self.factory() as db:
            imports = db.scalars(select(PublicationImport).where(PublicationImport.owner_id == self.owner)).all()
            self.assertEqual(len(imports), 1)

    def test_crash_after_ingestion_reservation_recovers_without_second_download_or_job(self):
        run = self.discovery()
        approved = self.service.approve(self.owner, run["id"], [run["papers"][0]["id"]])
        import_id = approved["papers"][0]["import_id"]
        from src.workers.jobs import reserve_upload

        def crash(*args, **kwargs):
            reserve_upload(*args, **kwargs)
            raise SystemExit("process death before acquisition mapping commit")

        with patch("src.workers.acquisition.reserve_upload", side_effect=crash), self.assertRaises(SystemExit):
            acquire(import_id, factory=self.factory, source=self.source, publisher=self.publisher)
        acquire(import_id, factory=self.factory, source=self.source, publisher=self.publisher)
        self.assertEqual(self.source.download.call_count, 1)
        with self.factory() as db:
            self.assertEqual(len(db.scalars(select(IngestionJob).where(IngestionJob.owner_id == self.owner)).all()), 1)
            self.assertEqual(db.get(PublicationImport, import_id).status, "ingesting")


if __name__ == "__main__":
    unittest.main()
