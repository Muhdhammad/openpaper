import { useState } from "react";
import Icon from "./Icons";

const actionLabels = {
  inspect_library: ["Checking the paper library", "Reviewing the titles and metadata in your selection."],
  ask_library: ["Searching your papers", "Retrieving and ranking passages for the answer."],
  search_papers: ["Searching for papers", "Looking for relevant publications and following citation links."],
  search_arxiv: ["Searching arXiv", "Looking for papers that match your topic and date range."],
  assess_discovery: ["Reviewing search results", "Checking topic relevance and coverage."],
  assess_evidence: ["Checking the evidence", "Comparing retrieved passages with the question."],
  refine_library: ["Searching for missing evidence", "Running a focused second search in your selected papers."],
};

const finishedStatuses = new Set(["complete", "failed", "cancelled", "stopped"]);
const cardTitles = {
  complete: "Research complete",
  failed: "Research failed",
  stopped: "Research stopped",
  cancelled: "Research cancelled",
  awaiting_selection: "Waiting for paper selection",
  waiting_papers: "Waiting for papers",
  importing: "Importing papers",
};

/** Public workflow activity, displayed in the order reported by the run. */
export default function ResearchActivity({ run, executing, onResume, onCancel, enabled }) {
  const [open, setOpen] = useState(null);
  const status = run?.status ?? "queued";
  const finished = finishedStatuses.has(status);
  const working = !cardTitles[status] || status === "importing";
  const expanded = open ?? !finished;
  const actions = run?.actions ?? [];
  const title = run?.cancel_requested && !finished ? "Stopping research…" : cardTitles[status] ?? "Thinking…";
  const latest = actions.at(-1);
  const currentAction = working && latest?.status === "running" ? actionLabels[latest.name]?.[0] : null;
  const planning = !finished && working && status !== "importing" && !actions.length;
  const checkingResults = status === "running" && !run.cancel_requested && latest && latest.status !== "running";
  const announcement = run?.cancel_requested ? run.message : currentAction || run?.message || "Planning the next step.";
  const canResume = run && !finished && !executing && enabled && !run.cancel_requested &&
    status !== "importing" && (status !== "awaiting_selection" || run.selection_ids?.length > 0);

  return (
    <section className="research-activity" aria-label="Research activity">
      <button type="button" className="research-toggle" aria-expanded={expanded} onClick={() => setOpen(!expanded)}>
        <span className={working ? "research-orb is-active" : "research-orb"} aria-hidden="true" />
        <span>{title}</span>
        <Icon name="chevronDown" size={15} className="research-chevron" />
      </button>
      <span className="chat-sr-only" role="status">{announcement}</span>
      {expanded && <div className="research-details">
        <ol className="research-timeline">
          {(planning || actions.length > 0) && <ResearchStep state={planning ? "running" : "complete"} title="Planning"
            detail={run?.workflow === "discover" ? "Choosing a search strategy for your topic." : "Choosing how to handle your request."} />}
          {actions.map((action) => {
            const [label, detail] = actionLabels[action.name] ?? ["Working on your request"];
            const state = finished && action.status === "running" ? "waiting" : action.status;
            return <ResearchStep key={action.id} state={state} title={label} detail={detail} />;
          })}
          {checkingResults && <ResearchStep state="running" title="Continuing research" detail="Preparing the next step." />}
          {(cardTitles[status] || run?.cancel_requested) && <ResearchStep
            state={status === "importing" ? "running" : status === "failed" ? "failed" : status === "complete" ? "complete" : "waiting"}
            title={run.message} detail={status === "waiting_papers" ? run.question : null} />}
        </ol>
        {run && !finished && <div className="research-controls">
          {canResume && <button type="button" onClick={() => onResume(run)}>Resume research</button>}
          <button type="button" onClick={() => onCancel(run)} disabled={run.cancel_requested}>
            {status === "importing" ? "Close research" : "Cancel research"}
          </button>
        </div>}
      </div>}
    </section>
  );
}

function ResearchStep({ state, title, detail }) {
  return (
    <li className="research-step" data-state={state}>
      <span className="research-step-marker" aria-hidden="true">
        {state === "complete" && <Icon name="check" size={12} />}
        {state === "running" && <span className="research-orb is-active" />}
        {state === "failed" && <Icon name="x" size={12} />}
      </span>
      <div><div className="research-step-title">{title}</div>{detail && <p>{detail}</p>}</div>
    </li>
  );
}
