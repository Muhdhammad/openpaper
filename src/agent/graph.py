"""A small model/tool StateGraph with explicit application-enforced budgets."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph


class ResearchState(TypedDict, total=False):
    """Persist native provider messages and progress, never public caller identity."""

    run_id: str
    document_ids: list[str]
    deadline: str
    messages: list[dict]
    pending: list[dict]
    responses: list[dict]
    action_count: int
    result: dict
    await_ready: bool
    discovery_result: dict
    discovery_pass: int
    discovery_gaps: list[str]
    refine_discovery: bool
    revised_keywords: list[str]
    selection_approved: bool
    candidate_result: dict
    evidence_pass: int
    evidence_gaps: list[str]
    claim_review_passed: bool
    refine_evidence: bool
    retrieval_revision: str
    focus_ids: list[str]
    new_evidence: bool


def build_graph(service, owner_id: str, run_id: str, checkpointer):
    """Bind authority outside graph/model inputs, and checkpoint each node output."""
    def model(state: ResearchState):
        """Let the configured model choose a tool; count attempts before calling it."""
        return service.model_step(owner_id, run_id, state)

    def tool(state: ResearchState):
        """Execute one validated action, recording its output before the checkpoint."""
        return service.tool_step(owner_id, run_id, state)

    def route(state: ResearchState):
        """Stop after a grounded answer; otherwise process calls or ask the model."""
        if state.get("result") is not None:
            return END
        return "tool" if state.get("pending") else "model"

    def after_tool(state: ResearchState):
        """Keep discovery refinement separate from answer-evidence refinement."""
        if state.get("discovery_result") is not None:
            return "discovery_check"
        if state.get("candidate_result") is not None:
            return "evidence_check"
        return route(state)

    builder = StateGraph(ResearchState)
    builder.add_node("model", model)
    builder.add_node("tool", tool)
    for name in ("prepare", "discovery_check", "discovery_refine", "selection", "imports", "evidence_check", "evidence_refine"):
        method = {"prepare": "prepare_step", "selection": "selection_step", "imports": "import_step"}.get(name, name)
        builder.add_node(name, lambda state, method=method: getattr(service, method)(owner_id, run_id, state))
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "model")
    builder.add_conditional_edges("model", route, {"tool": "tool", END: END, "model": "model"})
    builder.add_conditional_edges("tool", after_tool, {"tool": "tool", END: END, "model": "model", "discovery_check": "discovery_check", "evidence_check": "evidence_check"})
    builder.add_conditional_edges("discovery_check", lambda state: "discovery_refine" if state.get("refine_discovery") else "selection")
    builder.add_edge("discovery_refine", "discovery_check")
    builder.add_conditional_edges("selection", lambda state: END if state.get("result") is not None else "imports")
    builder.add_edge("imports", END)
    builder.add_conditional_edges("evidence_check", lambda state: "evidence_refine" if state.get("refine_evidence") else END)
    builder.add_edge("evidence_refine", "evidence_check")
    return builder.compile(checkpointer=checkpointer)
