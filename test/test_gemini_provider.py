"""Characterize Gemini's request bounds, assessment validation and selection."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from pydantic import BaseModel, ValidationError

from src.core.config import CONFIG
from src.providers import gemini, llm


class Coverage(BaseModel):
    adequate: bool


class GeminiProviderTests(unittest.TestCase):
    def test_gemini_client_uses_the_configured_key_and_timeout(self):
        with patch.multiple(CONFIG, GEMINI_API_KEY="fixture-key", LLM_TIMEOUT_SECONDS=7), patch.object(gemini.genai, "Client") as sdk:
            self.assertIs(gemini.client(), sdk.return_value)
        settings = sdk.call_args.kwargs
        self.assertEqual(settings["api_key"], "fixture-key")
        self.assertEqual(settings["http_options"].timeout, 7000)
        self.assertEqual(settings["http_options"].retry_options.attempts, 1)

    def test_assessment_requests_json_and_validates_the_response(self):
        connection = Mock()
        generate = connection.models.generate_content
        generate.side_effect = (
            SimpleNamespace(text='{"adequate": true}'), SimpleNamespace(text='{"unrelated": true}'),
        )
        with patch.object(gemini, "client", return_value=nullcontext(connection)):
            adapter = gemini.GeminiController()
            self.assertEqual(adapter.assess("Check the evidence", Coverage, "fixture-model", timeout=0.0001), {"adequate": True})
            with self.assertRaises(ValidationError):
                adapter.assess("Check the evidence", Coverage, "fixture-model", timeout=2)
        self.assertEqual(generate.call_count, 2)
        settings = generate.call_args_list[0].kwargs
        self.assertEqual(settings["model"], "fixture-model")
        self.assertEqual(settings["contents"], "Check the evidence")
        self.assertEqual(settings["config"].response_mime_type, "application/json")
        self.assertEqual(settings["config"].response_json_schema, Coverage.model_json_schema())
        self.assertEqual(settings["config"].http_options.timeout, 1)
        self.assertEqual(settings["config"].http_options.retry_options.attempts, 1)

    def test_gemini_selection_requires_its_own_key(self):
        with patch.multiple(CONFIG, AGENT_PROVIDER="GEMINI", AGENT_ENABLED=True, GEMINI_API_KEY=None, DEEPSEEK_API_KEY="other"):
            self.assertFalse(llm.agent_configured())
            with patch.object(CONFIG, "GEMINI_API_KEY", "fixture-key"):
                self.assertTrue(llm.agent_configured())
                self.assertIsInstance(llm.controller(), gemini.GeminiController)
