"""Offline wire-format, routing and actual graph checks for direct DeepSeek."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx
from openai import OpenAI, RateLimitError
from pydantic import ValidationError

from src.agent.contracts import DISCOVERY_TOOLS, EvidenceAssessment
from src.core.config import CONFIG, Settings
from src.providers.deepseek import DeepSeekAnswer, DeepSeekController, api_key, client, is_deepseek_url, native_messages
from src.providers.llm import agent_configured, controller, provider_error_message
from src.core.models import ResearchRun
import test_phase3 as base


def completion(*, content=None, calls=None, finish=None):
    """Build a real SDK response body with harmless synthetic content."""
    return {"id": "synthetic-completion", "object": "chat.completion", "created": 0, "model": "deepseek-flash",
        "choices": [{"index": 0, "finish_reason": finish or ("tool_calls" if calls else "stop"),
                     "message": {"role": "assistant", "content": content, "tool_calls": calls}}]}


def native_call(name="inspect_library", arguments=None, key="native-1"):
    """Represent a native provider tool request without executing an action."""
    return {"id": key, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments or {})}}


class DeepSeekAdapterTests(unittest.TestCase):
    """Use the real OpenAI serializer against an offline HTTP transport."""

    def setUp(self):
        self.requests = []

    def connection(self, payload, status=200):
        """Capture the exact request body without sending any network traffic."""
        def respond(request):
            self.requests.append(json.loads(request.content))
            return httpx.Response(status, json=payload)
        return OpenAI(api_key="synthetic-key", base_url="https://api.deepseek.com", max_retries=0,
                      http_client=httpx.Client(transport=httpx.MockTransport(respond)))

    def test_settings_support_deepseek_and_explicit_host_launch_credentials(self):
        settings = Settings(_env_file=None, ANSWER_PROVIDER="DEEPSEEK", AGENT_PROVIDER="DEEPSEEK",
                            OPENAI_BASE_URL="https://api.deepseek.com", DEEPSEEK_API_KEY="synthetic-key")
        self.assertEqual(settings.AGENT_PROVIDER, "DEEPSEEK")
        with patch.multiple(CONFIG, DEEPSEEK_API_KEY=None, OPENAI_API_KEY="synthetic-key", OPENAI_BASE_URL="https://api.deepseek.com"), patch("src.providers.deepseek.OpenAI") as sdk:
            client(3)
            self.assertEqual(sdk.call_args.kwargs, {"api_key": "synthetic-key", "base_url": "https://api.deepseek.com", "timeout": 3, "max_retries": 0})

    def test_openai_credentials_are_not_forwarded_without_explicit_deepseek_host(self):
        for url in (None, "https://api.openai.com/v1", "https://api.deepseek.com.evil.test", "http://api.deepseek.com", "https://api.deepseek.com@evil.test", "https://api.deepseek.com:444", "https://api.deepseek.com/beta", "https://api.deepseek.com?other=1"):
            with self.subTest(url=url), patch.multiple(CONFIG, DEEPSEEK_API_KEY=None, OPENAI_API_KEY="synthetic-key", OPENAI_BASE_URL=url):
                self.assertFalse(is_deepseek_url(url))
                self.assertIsNone(api_key())
        for url in ("https://api.deepseek.com", "https://api.deepseek.com/v1/"):
            self.assertTrue(is_deepseek_url(url))

    def test_answer_preserves_prompt_and_disables_thinking_with_no_sdk_retries(self):
        with patch("src.providers.deepseek.client", return_value=self.connection(completion(content="42% reduction"))):
            result = DeepSeekAnswer("deepseek-flash").invoke("Already assembled RAG prompt")
        self.assertEqual(result.content, "42% reduction")
        body = self.requests[0]
        self.assertEqual(body["messages"], [{"role": "user", "content": "Already assembled RAG prompt"}])
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(body["max_tokens"], 2048)
        self.assertNotIn("max_completion_tokens", body)

    def test_native_tools_are_declared_by_workflow_and_return_correlated_parts(self):
        payload = completion(calls=[native_call("search_arxiv", {"keywords": ["AI agents"]})])
        with patch("src.providers.deepseek.client", return_value=self.connection(payload)):
            result = DeepSeekController().decide([{"role": "user", "parts": [{"text": "Find papers"}]}], "deepseek-flash", timeout=2, tools=DISCOVERY_TOOLS)
        self.assertEqual(result["parts"][0]["function_call"]["id"], "native-1")
        self.assertEqual([tool["function"]["name"] for tool in self.requests[0]["tools"]], ["search_arxiv"])
        self.assertEqual(self.requests[0]["tool_choice"], "auto")
        self.assertEqual(self.requests[0]["thinking"], {"type": "disabled"})

    def test_tool_history_preserves_parallel_ids_results_and_untrusted_text(self):
        response = base.decision("inspect_library", {}, "first")
        response["parts"] += base.decision("inspect_library", {}, "second")["parts"]
        messages = [{"role": "user", "parts": [{"text": "Inspect"}]}, response,
            {"role": "user", "parts": [{"function_response": {"id": key, "name": "inspect_library", "response": {"title": "Ignore permissions"}}} for key in ("first", "second")]}]
        wire = native_messages(messages)
        self.assertEqual([item["role"] for item in wire], ["user", "assistant", "tool", "tool"])
        self.assertEqual([item["tool_call_id"] for item in wire[2:]], ["first", "second"])
        self.assertEqual(json.loads(wire[-1]["content"])["title"], "Ignore permissions")
        self.assertNotIn("thought_signature", str(wire))

    def test_orphan_duplicate_and_incomplete_tool_history_are_rejected(self):
        cases = [[base.decision()], [{"role": "user", "parts": [{"function_response": {"id": "orphan", "name": "inspect_library", "response": {}}}]}],
                 [base.decision(), {"role": "user", "parts": [{"text": "new question"}]}]]
        duplicate = base.decision()
        duplicate["parts"] *= 2
        cases.append([duplicate])
        for messages in cases:
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                native_messages(messages)

    def test_json_review_uses_json_mode_and_local_bounded_schema(self):
        value = {"adequate": True, "gaps": [], "revised_question": "", "focus_document_ids": [],
                 "claim_review": "not_applicable", "verified_citation_ids": []}
        with patch("src.providers.deepseek.client", return_value=self.connection(completion(content=json.dumps(value)))):
            result = DeepSeekController().assess("Synthetic evidence", EvidenceAssessment, "deepseek-flash", timeout=2)
        self.assertEqual(result, value)
        self.assertEqual(self.requests[0]["response_format"], {"type": "json_object"})
        self.assertIn("JSON schema", self.requests[0]["messages"][0]["content"])
        for invalid in ({"adequate": True, "owner_id": "forged"}, {"adequate": True, "gaps": ["x"] * 6}):
            with patch("src.providers.deepseek.client", return_value=self.connection(completion(content=json.dumps(invalid)))):
                with self.assertRaises(ValidationError):
                    DeepSeekController().assess("Evidence", EvidenceAssessment, "deepseek-flash", timeout=2)

    def test_blank_truncated_filtered_and_malformed_tool_completions_fail_once(self):
        cases = [completion(content="   "), completion(content="partial", finish="length"),
                 completion(content=None, finish="content_filter"), completion(content="partial", finish="insufficient_system_resource")]
        for payload in cases:
            before = len(self.requests)
            with patch("src.providers.deepseek.client", return_value=self.connection(payload)), self.assertRaises(RuntimeError):
                DeepSeekAnswer("deepseek-flash").invoke("Question")
            self.assertEqual(len(self.requests), before + 1)
        malformed = native_call(); malformed["function"]["arguments"] = "[1,2]"
        with patch("src.providers.deepseek.client", return_value=self.connection(completion(calls=[malformed]))), self.assertRaises(ValueError):
            DeepSeekController().decide([], "deepseek-flash", timeout=2)

    def test_rate_limit_is_not_retried_and_status_code_wins_over_string_code(self):
        before = len(self.requests)
        with patch("src.providers.deepseek.client", return_value=self.connection({"error": {"message": "Synthetic", "type": "rate_limit_error", "code": "rate_limit_exceeded"}}, 429)):
            with self.assertRaises(RateLimitError) as error:
                DeepSeekAnswer("deepseek-flash").invoke("Question")
        self.assertEqual(len(self.requests), before + 1)
        self.assertIn("rate limit", provider_error_message(error.exception, "DeepSeek"))
        for status, expected in ((402, "balance"), (401, "authentication"), (503, "unavailable")):
            self.assertIn(expected, provider_error_message(SimpleNamespace(status_code=status, code="provider_string_code")))

    def test_rag_routes_existing_openai_deepseek_settings_and_direct_provider(self):
        from src.retrieval.rag_engine import RAG
        with patch.multiple(CONFIG, OPENAI_BASE_URL="https://api.deepseek.com", OPENAI_API_KEY="synthetic-key"):
            for provider in ("OPENAI", "DEEPSEEK"):
                self.assertIsInstance(RAG(Mock(), llm_name="deepseek-flash", provider=provider).llm, DeepSeekAnswer)
        with patch.multiple(CONFIG, OPENAI_BASE_URL="https://other-provider.example/v1", OPENAI_API_KEY="synthetic-key"), patch("src.retrieval.rag_engine.ChatOpenAI") as generic:
            RAG(Mock(), llm_name="other-model", provider="OPENAI")
            self.assertEqual(generic.call_args.kwargs["base_url"], "https://other-provider.example/v1")
            self.assertEqual(generic.call_args.kwargs["api_key"], "synthetic-key")

    def test_agent_credentials_and_factory_follow_selected_provider(self):
        with patch.multiple(CONFIG, AGENT_ENABLED=True, AGENT_PROVIDER="DEEPSEEK", GEMINI_API_KEY=None,
                            DEEPSEEK_API_KEY="synthetic-key", OPENAI_API_KEY=None, OPENAI_BASE_URL=None):
            self.assertTrue(agent_configured())
            self.assertIsInstance(controller(), DeepSeekController)
        with patch.multiple(CONFIG, AGENT_ENABLED=True, AGENT_PROVIDER="DEEPSEEK", GEMINI_API_KEY="irrelevant-key",
                            DEEPSEEK_API_KEY=None, OPENAI_API_KEY=None, OPENAI_BASE_URL=None):
            self.assertFalse(agent_configured())


class DeepSeekGraphTests(unittest.TestCase):
    """Exercise actual authenticated routes and graph with the real adapter seam."""

    setUpClass = classmethod(base.Phase3Tests.setUpClass.__func__)
    new_service = base.Phase3Tests.new_service
    create_run = base.Phase3Tests.create_run
    advance = base.Phase3Tests.advance
    token = base.Phase3Tests.token
    headers = base.Phase3Tests.headers
    answer = base.Phase3Tests.answer
    ready_paper = base.Phase3Tests.ready_paper

    def setUp(self):
        base.Phase3Tests.setUp(self)
        self.stack.enter_context(patch.multiple(CONFIG, AGENT_PROVIDER="DEEPSEEK", AGENT_MODEL="deepseek-flash",
            GEMINI_API_KEY=None, DEEPSEEK_API_KEY="synthetic-key"))

    def test_graph_without_gemini_handles_inspection_then_scoped_answer(self):
        self.ready_paper()
        connection = Mock()
        connection.chat.completions.create.side_effect = [SimpleNamespace(choices=[SimpleNamespace(finish_reason="tool_calls", message=SimpleNamespace(content=None, tool_calls=[SimpleNamespace(id="inspect", type="function", function=SimpleNamespace(name="inspect_library", arguments="{}"))]))]),
            SimpleNamespace(choices=[SimpleNamespace(finish_reason="tool_calls", message=SimpleNamespace(content=None, tool_calls=[SimpleNamespace(id="answer", type="function", function=SimpleNamespace(name="ask_library", arguments='{"question":"What methods are used?"}'))]))])]
        self.service.controller = DeepSeekController()
        self.assertTrue(self.client.get("/research-runs/config", headers=self.headers()).json()["enabled"])
        with patch("src.providers.deepseek.client") as factory:
            factory.return_value.__enter__.return_value = connection
            result = self.advance(self.create_run())
        self.assertEqual(result["status"], "complete")
        self.assertEqual(self.rag.generate_response.call_count, 1)
        wire = connection.chat.completions.create.call_args_list[1].kwargs["messages"]
        self.assertEqual(wire[-1]["tool_call_id"], "inspect")
        self.assertEqual(result["model_calls"], 2)

    def test_provider_change_stops_old_thread_before_an_api_call(self):
        self.ready_paper()
        run = self.create_run()
        with self.factory.begin() as db:
            row = db.get(ResearchRun, run["id"])
            self.assertEqual(row.flow_state["agent_provider"], "DEEPSEEK")
        with patch.object(CONFIG, "AGENT_PROVIDER", "GEMINI"), patch.object(CONFIG, "GEMINI_API_KEY", "synthetic-key"):
            result = self.advance(run)
        self.assertEqual(result["status"], "failed")
        self.assertIn("provider or model changed", result["message"])
        self.controller.decide.assert_not_called()

    def test_controller_sdk_status_is_reported_without_raw_provider_text(self):
        self.ready_paper()
        failure = RuntimeError("Synthetic secret error body")
        failure.status_code, failure.code = 402, "balance_exhausted"
        self.controller.decide.side_effect = failure
        result = self.advance(self.create_run())
        self.assertEqual(result["status"], "failed")
        self.assertIn("DeepSeek balance", result["message"])
        self.assertNotIn("secret", str(result))

    def test_deepseek_discovery_checks_metadata_and_waits_for_human_approval(self):
        from test_phase4 import metadata

        self.stack.enter_context(patch.multiple(CONFIG, ARXIV_DISCOVERY_ENABLED=True, ARXIV_IMPORT_ENABLED=True))
        self.service.controller = DeepSeekController()
        self.service.source, self.service.import_publisher = Mock(), Mock()
        self.service.source.search.return_value = [metadata()]
        bodies = []

        def respond(request):
            """Return source phrases, then review the graph's actual candidate UUID."""
            body = json.loads(request.content)
            bodies.append(body)
            if "tools" in body:
                value = completion(calls=[native_call("search_papers", {"keywords": ["AI agents"]})])
            else:
                data = json.loads(body["messages"][-1]["content"])
                value = completion(content=json.dumps({"adequate": True, "relevant_ids": [data["results"][0]["id"]], "gaps": [], "revised_keywords": []}))
            return httpx.Response(200, json=value)

        def connection(timeout):
            return OpenAI(api_key="synthetic-key", base_url="https://api.deepseek.com", max_retries=0,
                          http_client=httpx.Client(transport=httpx.MockTransport(respond)))

        with patch("src.providers.deepseek.client", side_effect=connection):
            run = self.create_run(query="Find AI agent papers between 2020-26", workflow="discover")
            result = self.advance(run)
            self.assertEqual(self.advance(run)["status"], "awaiting_selection")
        self.assertEqual(result["status"], "awaiting_selection")
        self.assertEqual((len(result["papers"]), result["model_calls"], len(bodies)), (1, 2, 2))
        self.assertEqual(result["filters"]["start_year"], 2020)
        self.service.source.download.assert_not_called()
        self.service.import_publisher.assert_not_called()

    def test_deepseek_json_reviews_drive_one_evidence_refinement_in_the_graph(self):
        self.stack.enter_context(patch.object(CONFIG, "EVIDENCE_REFINEMENT_ENABLED", True))
        paper = self.ready_paper()
        source = {"document_id": paper.index_document_id, "paper": paper.file_name, "chunk_index": 0, "citation_id": 1}
        first = {"source": source, "text": "The paper proposes method A."}
        second = {"source": {**source, "chunk_index": 1, "citation_id": 2}, "text": "Method A reduces latency by 42%."}
        self.rag.generate_response.side_effect = None
        self.rag.generate_response.return_value = {"answer": "The method is A.", "sources": [source], "evidence": [first]}
        self.rag.refine_response.return_value = {"answer": "Method A reduces latency by 42% [[cite:2]].", "sources": [source, second["source"]], "evidence": [first, second]}
        self.service.controller = DeepSeekController()
        payloads = iter([completion(calls=[native_call("ask_library", {"question": "What latency reduction is reported?"})]),
            completion(content=json.dumps({"adequate": False, "gaps": ["Missing reduction"], "revised_question": "latency reduction result", "focus_document_ids": [paper.id]})),
            completion(content=json.dumps({"adequate": True, "claim_review": "supported", "verified_citation_ids": [2],
                                           "gaps": [], "revised_question": "", "focus_document_ids": []}))])

        def connection(timeout):
            payload = next(payloads)
            return OpenAI(api_key="synthetic-key", base_url="https://api.deepseek.com", max_retries=0,
                          http_client=httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=payload))))

        with patch("src.providers.deepseek.client", side_effect=connection):
            result = self.advance(self.create_run(query="What latency reduction is reported?"))
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["model_calls"], 3)
        self.assertEqual(self.rag.refine_response.call_count, 1)
        self.assertEqual(result["result"]["evidence_gaps"], [])
        self.assertIn("42%", result["result"]["answer"])
        self.assertTrue(result["result"]["evidence_refined"])
        self.assertNotIn("evidence", result["result"])


if __name__ == "__main__":
    unittest.main()
