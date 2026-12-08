"""Opt-in synthetic native-tool and coverage checks for the selected provider."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from src.agent.contracts import TOOLS
from src.agent.contracts import EvidenceAssessment
from src.core.config import CONFIG
from src.providers.llm import controller, provider_error_message


def main():
    """Use synthetic data only; exit unsuccessfully if native calling is unavailable."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(f"data/validation/{CONFIG.AGENT_PROVIDER.lower()}-probe.json"))
    parser.add_argument("--full", action="store_true", help="Also check tool-result feedback, JSON coverage and a tiny synthetic answer")
    args = parser.parse_args()
    started = perf_counter()
    try:
        adapter = controller()
        messages = [{"role": "user", "parts": [{"text": "Use inspect_library now to list my ready papers. Do not answer directly."}]}]
        response = adapter.decide(messages,
            CONFIG.AGENT_MODEL, timeout=CONFIG.LLM_TIMEOUT_SECONDS)
        calls = [p["function_call"] for p in response.get("parts", []) if p.get("function_call")]
        if not calls or calls[0].get("name") != "inspect_library":
            raise RuntimeError("Expected a native inspect_library function call")
        TOOLS["inspect_library"][0].model_validate(calls[0].get("args", {}))
        report = {"provider": CONFIG.AGENT_PROVIDER, "model": CONFIG.AGENT_MODEL, "native_function_call": True, "tool": calls[0]["name"]}
        if args.full:
            if len(calls) != 1:
                raise RuntimeError("The synthetic probe expected one inspection call")
            tool_result = {"name": "inspect_library", "response": {"papers": [{"id": "00000000-0000-4000-8000-000000000001", "file_name": "synthetic.pdf", "chunks": 1}], "total_matches": 1, "truncated": False}}
            if calls[0].get("id"):
                tool_result["id"] = calls[0]["id"]
            messages += [response, {"role": "user", "parts": [{"function_response": tool_result}]},
                {"role": "user", "parts": [{"text": "Now call ask_library to answer: What result does synthetic.pdf report?"}]}]
            followup = adapter.decide(messages, CONFIG.AGENT_MODEL, timeout=CONFIG.LLM_TIMEOUT_SECONDS)
            followup_calls = [part["function_call"] for part in followup.get("parts", []) if part.get("function_call")]
            if not followup_calls or followup_calls[0]["name"] != "ask_library":
                raise RuntimeError("Expected a correlated follow-up library call")
            TOOLS["ask_library"][0].model_validate(followup_calls[0]["args"])
            report["tool_result_feedback"] = True
            review = adapter.assess(json.dumps({"task": "Assess whether the supplied evidence supports the answer; return JSON matching the schema.",
                "question": "What result is reported?", "answer": "A 42% reduction.",
                "evidence": "The synthetic experiment reported a 42% reduction."}), EvidenceAssessment,
                CONFIG.AGENT_MODEL, timeout=CONFIG.LLM_TIMEOUT_SECONDS)
            if not review["adequate"]:
                raise RuntimeError("Synthetic evidence was not recognized")
            report["validated_json_review"] = True
            if CONFIG.AGENT_PROVIDER == "DEEPSEEK":
                from src.providers.deepseek import DeepSeekAnswer
                answer = DeepSeekAnswer(CONFIG.ANSWER_MODEL).invoke("Use only this synthetic context: the result was a 42% reduction. What result was reported? Answer in one short sentence.")
                if "42" not in answer.content:
                    raise RuntimeError("Synthetic answer did not use supplied evidence")
                report["synthetic_answer"] = True
        report["elapsed_ms"] = int((perf_counter() - started) * 1000)
    except Exception as exc:
        report = {"provider": CONFIG.AGENT_PROVIDER, "model": CONFIG.AGENT_MODEL, "native_function_call": False,
            "error_type": type(exc).__name__, "status": getattr(exc, "status_code", None) or getattr(exc, "code", None),
            "message": provider_error_message(exc), "elapsed_ms": int((perf_counter() - started) * 1000)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    raise SystemExit(0 if report["native_function_call"] else 1)


if __name__ == "__main__":
    main()
