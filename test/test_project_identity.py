"""Verify the project rename across publishers, workers and persisted state."""

import os
import unittest
from unittest.mock import patch
from uuid import uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.engine import make_url

from src.core.config import CONFIG
from src.core.database import database_engine


class ProjectIdentityTests(unittest.TestCase):
    def test_api_advertises_openpaper_without_changing_routes(self):
        from app import app

        schema = app.openapi()
        self.assertEqual(schema["info"]["title"], "OpenPaper")
        self.assertIn("/health", schema["paths"])
        self.assertIn("/documents", schema["paths"])
        self.assertIn("/query", schema["paths"])

    def test_publishers_resolve_to_registered_workers_on_the_openpaper_queue(self):
        from src.workers.acquisition import publish_import
        from src.workers.celery_app import celery_app
        from src.workers.jobs import publish_job

        celery_app.loader.import_default_modules()
        celery_app.finalize()
        with patch.object(celery_app, "send_task") as send:
            publish_job("fixture-job")
            publish_import("fixture-import")
        self.assertEqual([call.args[0] for call in send.call_args_list],
                         ["openpaper.ingest", "openpaper.acquire"])
        for call in send.call_args_list:
            task_name = call.args[0]
            self.assertIn(task_name, celery_app.tasks)
            route = celery_app.amqp.router.route({}, task_name)
            self.assertEqual(route["queue"].name, "openpaper-ingestion")


TEST_URL = os.environ.get("PHASE2_TEST_DATABASE_URL", "")


@unittest.skipUnless(TEST_URL, "Set PHASE2_TEST_DATABASE_URL to the isolated PostgreSQL test database")
class CheckpointSchemaRenameTests(unittest.TestCase):
    def test_existing_checkpoint_schema_records_survive_upgrade_and_downgrade(self):
        # This test changes the fixture schema and must never target a real app DB.
        if make_url(TEST_URL).database != "openpaper_phase2_test":
            raise RuntimeError("Refusing schema checks outside openpaper_phase2_test")
        engine = database_engine(TEST_URL)
        marker = "rename_probe_" + uuid4().hex
        config = Config("alembic.ini")
        with patch.object(CONFIG, "DATABASE_URL", TEST_URL):
            command.downgrade(config, "0003_publications")
            try:
                with engine.begin() as connection:
                    connection.execute(text(f"CREATE TABLE paperforge_agent.{marker} (value TEXT NOT NULL)"))
                    connection.execute(text(f"INSERT INTO paperforge_agent.{marker} VALUES ('saved-checkpoint')"))
                command.upgrade(config, "head")
                with engine.connect() as connection:
                    self.assertEqual(connection.execute(text(f"SELECT value FROM openpaper_agent.{marker}")).scalar_one(),
                                     "saved-checkpoint")
                command.downgrade(config, "0003_publications")
                with engine.connect() as connection:
                    self.assertEqual(connection.execute(text(f"SELECT value FROM paperforge_agent.{marker}")).scalar_one(),
                                     "saved-checkpoint")
            finally:
                command.upgrade(config, "head")
                with engine.begin() as connection:
                    connection.execute(text(f"DROP TABLE IF EXISTS openpaper_agent.{marker}"))
                engine.dispose()


if __name__ == "__main__":
    unittest.main()
