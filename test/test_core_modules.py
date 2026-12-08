"""Protect settings and shared SQL state when core modules move."""

from pathlib import Path
import unittest
from unittest.mock import patch

from src.core import auth, config, database, models


class CoreModuleTests(unittest.TestCase):
    def test_default_env_file_is_the_repository_env(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(config.Settings.model_config["env_file"], root / ".env")

    def test_auth_and_database_share_settings_and_models_share_registry(self):
        self.assertIs(auth.CONFIG, config.CONFIG)
        self.assertIs(database.CONFIG, config.CONFIG)
        self.assertIs(models.Base, database.Base)
        self.assertIs(models.Paper.metadata, database.Base.metadata)

    def test_an_engine_is_reused_for_the_same_url(self):
        url = "postgresql+psycopg://test:fixture@127.0.0.1:5432/core-fixture"
        database.database_engine.cache_clear()
        self.addCleanup(database.database_engine.cache_clear)
        with patch.object(database, "create_engine") as create:
            self.assertIs(database.database_engine(url), database.database_engine(url))
        create.assert_called_once_with(
            url, pool_pre_ping=True, pool_recycle=1800, connect_args={"connect_timeout": 5},
        )
