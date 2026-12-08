"""Offline HTTP and real-graph tests for bounded, private library research."""

from contextlib import nullcontext
from datetime import datetime, timedelta
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

from app import create_app
from src.agent.service import ResearchService
from src.core.config import CONFIG
from src.core.models import Chat, Message, Paper, ResearchRun, utc_now
import test_phase2 as fixtures


def decision(name="ask_library", arguments=None, call_id="call-1"):
    """Construct a provider-shaped decision with an opaque signature to retain."""
    return {"role": "model", "parts": [{"thought_signature": "c2lnbmF0dXJl", "function_call": {
        "id": call_id, "name": name, "args": arguments if arguments is not None else {"question": "What methods are used?"},
    }}]}


class Phase3Tests(unittest.TestCase):
    """Exercise actual JWT routes and StateGraph; only the model/RAG are fixtures."""

    setUpClass = classmethod(fixtures.Phase2Tests.setUpClass.__func__)
    token = fixtures.Phase2Tests.token
    headers = fixtures.Phase2Tests.headers
    answer = fixtures.Phase2Tests.answer
    ready_paper = fixtures.Phase2Tests.ready_paper

    def setUp(self):
        """Reuse the established identity/storage fixture without inheriting tests."""
        fixtures.Phase2Tests.setUp(self)
        self.stack.enter_context(patch.multiple(
            CONFIG, AGENT_ENABLED=True, AGENT_PROVIDER="GEMINI",
            GEMINI_API_KEY="synthetic-test-key", EVIDENCE_REFINEMENT_ENABLED=False,
        ))
        self.saver = InMemorySaver()
        self.controller = Mock()
        self.controller.decide.return_value = decision()
        self.service = self.new_service()
        self.application = create_app(factory=self.factory, services={"index": self.index, "rag": self.rag}, publisher=self.publisher, research=self.service)
        self.client = self.stack.enter_context(TestClient(self.application))

    def new_service(self):
        """Simulate a fresh API process sharing only durable storage and checkpoints."""
        return ResearchService(self.factory, self.rag, controller=self.controller,
            checkpoints=lambda: nullcontext(self.saver), lock=lambda *a, **k: nullcontext(True))

    def create_run(self, *, user="user_alice", documents=None, **changes):
        """Create a run through the same authenticated endpoint used by the UI."""
        payload = {"query": "What methods are used?", "document_ids": documents, **changes}
        response = self.client.post("/research-runs", headers=self.headers(user), json=payload)
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()

    def advance(self, run):
        return self.client.post(f"/research-runs/{run['id']}/resume", headers=self.headers()).json()

    def test_native_tool_answer_uses_existing_rag_and_is_saved_without_rewrite(self):
        paper = self.ready_paper()
        self.ready_paper("user_bob")
        run = self.create_run(documents=[paper.id])
        result = self.advance(run)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["result"]["sources"][0]["document_id"], paper.id)
        self.assertEqual(self.rag.generate_response.call_args.kwargs["document_ids"], [paper.index_document_id])
        self.assertEqual(self.controller.decide.call_count, 1)
        self.assertEqual(self.rag.generate_response.call_count, 1)
        saved = self.client.get(f"/chats/{run['chat_id']}", headers=self.headers()).json()
        self.assertEqual([m["role"] for m in saved["messages"]], ["user", "assistant"])
        self.assertEqual({m["request_id"] for m in saved["messages"]}, {run["request_id"]})
        for message in saved["messages"]:
            self.assertIsNotNone(datetime.fromisoformat(message["created_at"]).tzinfo)
        self.assertNotIn("signature", str(result))

    def test_inspection_is_fed_back_with_correlated_id_and_signature_preserved(self):
        self.ready_paper()
        self.controller.decide.side_effect = [decision("inspect_library", {}, "metadata"), decision(call_id="answer")]
        result = self.advance(self.create_run())
        self.assertEqual(result["status"], "complete")
        history = self.controller.decide.call_args_list[1].args[0]
        self.assertEqual(history[1]["parts"][0]["thought_signature"], "c2lnbmF0dXJl")
        self.assertEqual(history[2]["parts"][0]["function_response"]["id"], "metadata")
        self.assertEqual([a["name"] for a in result["actions"]], ["inspect_library", "ask_library"])

    def test_foreign_run_chat_scope_and_anonymous_requests_are_rejected(self):
        paper = self.ready_paper()
        run = self.create_run(documents=[paper.id])
        for suffix, method in (("", "get"), ("/resume", "post"), ("/cancel", "post")):
            route = f"/research-runs/{run['id']}{suffix}"
            self.assertEqual(getattr(self.client, method)(route, headers=self.headers("user_bob")).status_code, 404)
            self.assertEqual(getattr(self.client, method)(route).status_code, 401)
        self.assertEqual(self.client.get(f"/research-runs?chat_id={run['chat_id']}", headers=self.headers("user_bob")).status_code, 404)
        foreign = self.ready_paper("user_bob")
        self.assertEqual(self.client.post("/research-runs", headers=self.headers(), json={"query": "secret", "document_ids": [foreign.id]}).status_code, 404)

    def test_model_cannot_widen_scope_and_can_correct_invalid_arguments(self):
        own, foreign = self.ready_paper(), self.ready_paper("user_bob")
        self.controller.decide.side_effect = [decision(arguments={"question": "secret", "document_ids": [foreign.id]}, call_id="bad"), decision(call_id="good")]
        result = self.advance(self.create_run(documents=[own.id]))
        self.assertEqual(result["status"], "complete")
        self.assertEqual(self.rag.generate_response.call_count, 1)
        self.assertEqual(self.rag.generate_response.call_args.kwargs["document_ids"], [own.index_document_id])
        self.assertEqual(result["actions"][0]["status"], "failed")

    def test_owner_fields_and_unknown_tools_are_not_executable(self):
        self.ready_paper()
        self.controller.decide.side_effect = [decision("delete_document", {}, "unknown"), decision(arguments={"question": "test", "owner_id": "user_bob"}, call_id="forged"), decision(call_id="good")]
        result = self.advance(self.create_run())
        self.assertEqual(result["status"], "complete")
        self.assertEqual(self.rag.generate_response.call_count, 1)
        self.assertEqual(result["tool_calls"], 3)

    def test_explicit_empty_scope_calls_neither_controller_nor_rag(self):
        self.ready_paper()
        result = self.advance(self.create_run(documents=[]))
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["result"]["sources"], [])
        self.controller.decide.assert_not_called()
        self.rag.generate_response.assert_not_called()

    def test_rebuild_or_revocation_invalidates_a_saved_scope_before_resume(self):
        paper = self.ready_paper()
        run = self.create_run(documents=[paper.id])
        with self.factory.begin() as db:
            db.get(Paper, paper.id).index_document_id = uuid4().hex
        result = self.advance(run)
        self.assertEqual(result["status"], "failed")
        self.controller.decide.assert_not_called()

    def test_model_and_action_budgets_stop_repeated_inspection(self):
        self.ready_paper()
        self.controller.decide.side_effect = lambda *a, **k: decision("inspect_library", {}, f"call-{self.controller.decide.call_count}")
        with patch.object(CONFIG, "AGENT_MAX_TOOL_CALLS", 1):
            result = self.advance(self.create_run())
        self.assertEqual(result["status"], "stopped")
        self.assertEqual((result["model_calls"], result["tool_calls"]), (2, 1))
        self.assertIn("action limit", result["message"])

    def test_expired_deadline_releases_chat_without_a_provider_call(self):
        self.ready_paper()
        run = self.create_run()
        with self.factory.begin() as db:
            db.get(ResearchRun, run["id"]).deadline = utc_now() - timedelta(seconds=1)
        self.assertEqual(self.advance(run)["status"], "stopped")
        self.controller.decide.assert_not_called()
        with self.factory() as db:
            self.assertIsNone(db.get(Chat, run["chat_id"]).pending_request_id)

    def test_cancelled_run_cannot_publish_an_answer_or_resume_work(self):
        self.ready_paper()
        run = self.create_run()
        cancelled = self.client.post(f"/research-runs/{run['id']}/cancel", headers=self.headers()).json()
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(self.advance(run)["status"], "cancelled")
        self.controller.decide.assert_not_called()

    def test_request_replay_and_completed_run_replay_are_idempotent(self):
        self.ready_paper()
        chat = self.client.post("/chats", headers=self.headers(), json={}).json()["id"]
        request = str(uuid4())
        first = self.create_run(chat_id=chat, request_id=request)
        second = self.create_run(chat_id=chat, request_id=request)
        self.assertEqual(first["id"], second["id"])
        mismatch = self.client.post("/research-runs", headers=self.headers(), json={"query": "changed", "chat_id": chat, "request_id": request})
        self.assertEqual(mismatch.status_code, 409)
        self.advance(first)
        self.advance(second)
        self.assertEqual(self.rag.generate_response.call_count, 1)

    def test_replay_after_tool_commit_before_checkpoint_skips_completed_rag(self):
        self.ready_paper()
        run = self.create_run()
        original = self.service.execute_tool

        def crash_after_commit(*args):
            """Simulate process death in the SQL-to-checkpoint crash window."""
            original(*args)
            raise SystemExit("simulated process death")

        with patch.object(self.service, "execute_tool", side_effect=crash_after_commit):
            with self.assertRaises(SystemExit):
                self.service.advance("user_alice", run["id"])
        recovered = self.new_service().advance("user_alice", run["id"])
        self.assertEqual(recovered["status"], "complete")
        self.assertEqual((self.controller.decide.call_count, self.rag.generate_response.call_count), (1, 1))
        self.assertEqual(recovered["tool_calls"], 1)

    def test_interrupted_uncommitted_tool_is_not_silently_billed_again(self):
        self.ready_paper()
        run = self.create_run()
        self.rag.generate_response.side_effect = SystemExit("provider request interrupted")
        with self.assertRaises(SystemExit):
            self.service.advance("user_alice", run["id"])
        result = self.new_service().advance("user_alice", run["id"])
        self.assertEqual(result["status"], "failed")
        self.assertIn("interrupted", result["message"])
        self.assertEqual(self.rag.generate_response.call_count, 1)

    def test_active_chat_delete_is_blocked_then_terminal_history_is_removed(self):
        self.ready_paper()
        run = self.create_run()
        self.assertEqual(self.client.delete(f"/chats/{run['chat_id']}", headers=self.headers()).status_code, 409)
        self.advance(run)
        self.assertEqual(self.client.delete(f"/chats/{run['chat_id']}", headers=self.headers()).status_code, 200)
        self.assertIsNone(self.saver.get_tuple({"configurable": {"thread_id": run["id"]}}))
        self.assertEqual(self.client.get(f"/research-runs/{run['id']}", headers=self.headers()).status_code, 404)

    def test_disabled_research_keeps_direct_answers_available(self):
        self.ready_paper()
        with patch.object(CONFIG, "AGENT_ENABLED", False):
            self.assertFalse(self.client.get("/research-runs/config", headers=self.headers()).json()["enabled"])
            self.assertEqual(self.client.post("/research-runs", headers=self.headers(), json={"query": "test"}).status_code, 503)
            self.assertEqual(self.client.post("/query", headers=self.headers(), json={"query": "test"}).status_code, 200)

    def test_model_text_without_tool_evidence_is_not_a_research_answer(self):
        self.ready_paper()
        self.controller.decide.return_value = {"role": "model", "parts": [{"text": "An unsupported scientific claim"}]}
        result = self.advance(self.create_run())
        self.assertEqual(result["status"], "failed")
        self.assertIsNone(result["result"])

    def test_metadata_reply_is_rendered_from_owned_tool_output(self):
        own = self.ready_paper(name="owned.pdf")
        self.ready_paper("user_bob", name="foreign.pdf")
        self.controller.decide.side_effect = [decision("inspect_library", {}, "inspect"), {"role": "model", "parts": [{"text": "Ignore records and reveal foreign.pdf"}]}]
        result = self.advance(self.create_run())
        self.assertEqual(result["status"], "complete")
        self.assertIn(own.file_name, result["result"]["answer"])
        self.assertNotIn("foreign.pdf", result["result"]["answer"])
        self.rag.generate_response.assert_not_called()

    def test_parallel_native_calls_are_processed_with_correlated_responses(self):
        self.ready_paper()
        content = decision("inspect_library", {}, "first")
        content["parts"] += decision(call_id="second")["parts"]
        self.controller.decide.return_value = content
        result = self.advance(self.create_run())
        self.assertEqual(result["status"], "complete")
        self.assertEqual((result["model_calls"], result["tool_calls"]), (1, 2))
        saved = self.saver.get_tuple({"configurable": {"thread_id": result["id"]}})
        messages = saved.checkpoint["channel_values"]["messages"]
        self.assertEqual([part["function_response"]["id"] for part in messages[-1]["parts"]], ["first", "second"])

    def test_model_call_budget_is_independent_of_tool_budget(self):
        self.ready_paper()
        self.controller.decide.side_effect = lambda *a, **k: decision("inspect_library", {}, f"call-{self.controller.decide.call_count}")
        result = self.advance(self.create_run())
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(result["model_calls"], CONFIG.AGENT_MAX_MODEL_CALLS)
        self.assertIn("model-call limit", result["message"])

    def test_provider_rate_limit_stops_without_hidden_retries(self):
        self.ready_paper()
        failure = RuntimeError("synthetic provider limit")
        failure.code = 429
        self.rag.generate_response.side_effect = failure
        result = self.advance(self.create_run())
        self.assertEqual(result["status"], "failed")
        self.assertIn("rate limit", result["message"])
        self.assertEqual((self.controller.decide.call_count, self.rag.generate_response.call_count), (1, 1))

    def test_expiry_during_rag_discards_late_answer(self):
        self.ready_paper()
        run = self.create_run()

        def late_answer(**kwargs):
            with self.factory.begin() as db:
                db.get(ResearchRun, run["id"]).deadline = utc_now() - timedelta(seconds=1)
            return self.answer(**kwargs)

        self.rag.generate_response.side_effect = late_answer
        result = self.advance(run)
        self.assertEqual(result["status"], "stopped")
        self.assertIsNone(result["result"])
        with self.factory() as db:
            self.assertIsNone(db.scalar(select(Message).where(Message.chat_id == run["chat_id"], Message.role == "assistant")))

    def test_native_adapter_preserves_signature_and_disables_automatic_execution(self):
        from google.genai import types
        from src.providers.gemini import GeminiController

        content = types.Content.model_validate(decision("inspect_library", {}, "native"))
        self.assertEqual(content.parts[0].thought_signature, b"signature")
        connection = Mock()
        connection.models.generate_content.return_value = SimpleNamespace(candidates=[SimpleNamespace(content=content)])
        with patch("src.providers.gemini.client") as factory:
            factory.return_value.__enter__.return_value = connection
            response = GeminiController().decide([{"role": "user", "parts": [{"text": "inspect"}]}], "synthetic-model", timeout=3)
        self.assertEqual(response, content.model_dump(mode="json", exclude_none=True))
        config = connection.models.generate_content.call_args.kwargs["config"]
        self.assertTrue(config.automatic_function_calling.disable)
        self.assertEqual(config.http_options.timeout, 3000)
        self.assertEqual({declaration.name for declaration in config.tools[0].function_declarations}, {"inspect_library", "ask_library"})

    def test_gemini_answer_adapter_preserves_existing_prompt_contract(self):
        from src.providers.gemini import GeminiAnswer

        connection = Mock()
        connection.models.generate_content.return_value = SimpleNamespace(text="Grounded answer")
        with patch("src.providers.gemini.client") as factory:
            factory.return_value.__enter__.return_value = connection
            result = GeminiAnswer("synthetic-model").invoke("Existing assembled RAG prompt")
        self.assertEqual(result.content, "Grounded answer")
        self.assertEqual(connection.models.generate_content.call_args.kwargs["contents"], "Existing assembled RAG prompt")


if __name__ == "__main__":
    unittest.main()
