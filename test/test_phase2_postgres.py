"""Opt-in PostgreSQL integration checks; never run against an application database."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

import requests
from sqlalchemy import delete, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from src.core.config import CONFIG
from src.core.database import advisory_lock, database_engine, lock_key
from src.workers.jobs import dispatch_pending, ensure_user, reserve_upload
from src.core.models import IngestionJob, Paper, User, utc_now

TEST_URL = os.environ.get("PHASE2_TEST_DATABASE_URL", "")


@unittest.skipUnless(TEST_URL, "Set PHASE2_TEST_DATABASE_URL to the isolated PostgreSQL test database")
class PostgresIntegrationTests(unittest.TestCase):
    """Verify real row/advisory locks, durable dispatch and bounded retries."""

    @classmethod
    def setUpClass(cls):
        if make_url(TEST_URL).database != "openpaper_phase2_test":
            raise RuntimeError("Refusing tests outside openpaper_phase2_test")
        cls.engine = database_engine(TEST_URL)
        cls.factory = sessionmaker(cls.engine, expire_on_commit=False)

    @classmethod
    def tearDownClass(cls):
        """Close pooled test connections before the isolated server is stopped."""
        cls.engine.dispose()

    def setUp(self):
        self.settings = patch.multiple(CONFIG, DATABASE_URL=TEST_URL, INGESTION_MAX_RETRIES=2)
        self.settings.start()
        self.addCleanup(self.settings.stop)
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.upload_settings = patch.object(CONFIG, "UPLOAD_DIR", self.root)
        self.upload_settings.start()
        self.addCleanup(self.upload_settings.stop)
        self.owner = "user_test_" + uuid4().hex
        with self.factory() as db:
            ensure_user(db, self.owner)
        self.addCleanup(self.clean_records)

    def clean_records(self):
        """Remove only this test's namespaced records, never truncate shared tables."""
        with self.factory.begin() as db:
            db.execute(delete(IngestionJob).where(IngestionJob.owner_id == self.owner))
            db.execute(delete(Paper).where(Paper.owner_id == self.owner))
            db.execute(delete(User).where(User.id == self.owner))

    def reserve(self):
        pdf = self.root / f"{uuid4()}.pdf"
        pdf.write_bytes(b"%PDF-test-content")
        with self.factory() as db:
            job, paper, created = reserve_upload(db, self.owner, sha256(pdf.read_bytes()).hexdigest(), pdf, "same.pdf")
            return job.id, paper.id, created

    def test_concurrent_identical_uploads_have_one_durable_job(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = list(pool.map(lambda _: self.reserve(), range(2)))
        self.assertEqual(first[:2], second[:2])
        self.assertEqual({first[2], second[2]}, {True, False})

    def test_job_lock_rejects_duplicate_execution(self):
        name = f"openpaper:test:{uuid4()}"
        with advisory_lock(name, wait=False) as first:
            with advisory_lock(name, wait=False) as duplicate:
                self.assertTrue(first)
                self.assertFalse(duplicate)

    def test_exclusive_index_write_excludes_shared_read(self):
        name = f"openpaper:test-index:{uuid4()}"
        with advisory_lock(name):
            with advisory_lock(name, shared=True, wait=False) as reader:
                self.assertFalse(reader)
        with advisory_lock(name, shared=True, wait=False) as reader:
            self.assertTrue(reader)

    def test_lock_is_released_when_the_worker_connection_dies(self):
        name = f"openpaper:test-crash:{uuid4()}"
        connection = self.engine.connect().execution_options(isolation_level="AUTOCOMMIT")
        connection.execute(text("SELECT pg_advisory_lock(:key)"), {"key": lock_key(name)})
        connection.invalidate()  # Close the actual DB socket, as process death would.
        connection.close()
        with advisory_lock(name, wait=False) as acquired:
            self.assertTrue(acquired)

    def test_stale_processing_is_redispatched_but_live_work_is_not(self):
        job_id, _, _ = self.reserve()
        with self.factory.begin() as db:
            job = db.get(IngestionJob, job_id)
            job.status, job.heartbeat_at = "processing", utc_now()
        deliveries = []
        self.assertEqual(dispatch_pending(self.factory, publish=deliveries.append), 0)
        with self.factory.begin() as db:
            db.get(IngestionJob, job_id).heartbeat_at = utc_now() - timedelta(seconds=CONFIG.INGESTION_STALE_SECONDS + 1)
        self.assertEqual(dispatch_pending(self.factory, publish=deliveries.append), 1)
        self.assertEqual(deliveries, [job_id])

    def test_transient_failures_stop_at_the_retry_budget(self):
        from src.workers.worker import run_job
        job_id, paper_id, _ = self.reserve()
        index = Mock(collection_name=CONFIG.QDRANT_COLLECTION)
        index.document_index_status.return_value = None
        with patch("src.indexing.ingestion.ingest_pdf_to_qdrant", side_effect=requests.Timeout("timed out")) as ingest:
            for _ in range(3):
                with self.factory.begin() as db:
                    db.get(IngestionJob, job_id).available_at = utc_now() - timedelta(seconds=1)
                run_job(job_id, factory=self.factory, services=(object(), object(), index))
        self.assertEqual(ingest.call_count, 3)
        with self.factory() as db:
            job = db.get(IngestionJob, job_id)
            self.assertEqual((job.status, job.attempts), ("failed", 3))
            self.assertEqual(db.get(Paper, paper_id).status, "failed")


if __name__ == "__main__":
    unittest.main()
