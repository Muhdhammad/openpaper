import { useId, useState } from "react";
import Icon from "./Icons";
import arxivLogo from "./assets/discovery/arxiv.png";
import crossrefLogo from "./assets/discovery/crossref.svg";
import googleScholarLogo from "./assets/discovery/google-scholar.ico";
import openAlexLogo from "./assets/discovery/openalex.svg";
import semanticScholarLogo from "./assets/discovery/semantic-scholar.png";
import tavilyLogo from "./assets/discovery/tavily.svg";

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
export default function ResearchActivity({ run, executing, onResume, onCancel, enabled, onOpenPapers, resultsOpen }) {
  if (run?.workflow === "discover" && (run.actions?.some((action) => action.search_activity?.length) ||
      ["queued", "running"].includes(run.status))) {
    return <DiscoveryActivity run={run} executing={executing} onResume={onResume} onCancel={onCancel} enabled={enabled}
      onOpenPapers={onOpenPapers} resultsOpen={resultsOpen} />;
  }
  return <ResearchTimeline run={run} executing={executing} onResume={onResume} onCancel={onCancel} enabled={enabled} />;
}

function ResearchTimeline({ run, executing, onResume, onCancel, enabled }) {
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

const providerLogos = {
  arXiv: arxivLogo,
  Crossref: crossrefLogo,
  "Google Scholar": googleScholarLogo,
  OpenAlex: openAlexLogo,
  "Semantic Scholar": semanticScholarLogo,
  Tavily: tavilyLogo,
};

function resultCount(count) {
  if (count === 0) return "0 found";
  return count === 1 ? "1 paper" : `${count} papers`;
}

function DiscoveryActivity({ run, executing, onResume, onCancel, enabled, onOpenPapers, resultsOpen }) {
  const [expanded, setExpanded] = useState(true);
  const finished = finishedStatuses.has(run.status);
  const actions = run.actions ?? [];
  const passes = actions.filter((action) => action.search_activity?.length);
  const sources = new Set(passes.flatMap((action) => action.search_activity.map((step) => step.source)));
  const active = ["queued", "running"].includes(run.status);
  const ranking = active && actions.at(-1)?.name === "assess_discovery";
  const canResume = !finished && !executing && enabled && !run.cancel_requested &&
    run.status !== "importing" && (run.status !== "awaiting_selection" || run.selection_ids?.length > 0);
  const ranked = !active && Number.isInteger(run.ranked_paper_count);
  const resultsText = <>
    <Icon name="check" size={16} className="discovery-step-marker" />
    <Icon name="merge" size={16} />
    <strong>Combined and reranked results</strong>
    <span className="discovery-step-count">{resultCount(run.ranked_paper_count)}</span>
    {onOpenPapers && <Icon name="chevronRight" size={15} />}
  </>;

  return (
    <section className="research-activity discovery-activity" aria-label="Search activity">
      <button type="button" className="discovery-activity-toggle" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
        <Icon name="search" size={17} />
        <span>Search activity</span>
        {sources.size > 0 && <small>· {sources.size} {sources.size === 1 ? "source" : "sources"}</small>}
        <Icon name="chevronDown" size={15} className="research-chevron" />
      </button>
      {expanded && <div className="discovery-activity-body">
        {passes.map((pass, index) => (
          <div key={pass.id}>
            {index > 0 && <p className="discovery-activity-note">Refined search</p>}
            <ol className="discovery-steps">
              {[...pass.search_activity].sort((a, b) => Number(b.source === "Library") - Number(a.source === "Library"))
                .map((step) => <DiscoveryStep key={`${step.source}-${step.kind}`} step={step}
                  interrupted={pass.status !== "running" || !active} />)}
            </ol>
          </div>
        ))}
        {ranking && <p className="discovery-activity-note" role="status">Combining and reranking papers by relevance…</p>}
        {ranked && (onOpenPapers ? (
          <button type="button" className="discovery-rank-row" aria-expanded={resultsOpen}
            aria-controls={resultsOpen ? "publication-results-panel" : undefined} onClick={onOpenPapers}>{resultsText}</button>
        ) : <div className="discovery-rank-row">{resultsText}</div>)}
        {((active && !passes.length) || run.cancel_requested || ["failed", "stopped", "cancelled", "importing", "waiting_papers"].includes(run.status)) &&
          <p className="discovery-activity-note" role="status">{run.message}</p>}
        {!finished && <div className="research-controls discovery-activity-controls">
          {canResume && <button type="button" onClick={() => onResume(run)}>Resume research</button>}
          <button type="button" onClick={() => onCancel(run)} disabled={run.cancel_requested}>
            {run.status === "importing" ? "Close research" : "Cancel research"}
          </button>
        </div>}
      </div>}
    </section>
  );
}

function DiscoveryStep({ step, interrupted }) {
  const id = useId();
  const [hovered, setHovered] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [copyState, setCopyState] = useState("");
  const open = hovered || pinned;
  const status = interrupted && step.status === "running" ? "interrupted" : step.status;
  const library = step.source === "Library";
  const versions = step.kind === "versions";
  const label = versions ? (status === "running" ? "Checking arXiv versions" : "Checked arXiv versions") :
    `${status === "running" ? "Searching" : "Searched"} ${library ? "your Library" : step.source}`;
  const count = { running: "Searching…", failed: "Unavailable", interrupted: "Interrupted" }[status] ??
    (versions ? `${step.count} verified` : resultCount(step.count));
  const preview = step.detail || (library && step.count === 0 ? "No matching papers in your Library" : step.query);

  function close() {
    setHovered(false);
    setPinned(false);
    setCopyState("");
  }

  async function copyQuery() {
    try {
      await navigator.clipboard.writeText(step.query);
      setCopyState("Copied");
    } catch {
      setCopyState("Couldn’t copy. Select the query to copy it.");
    }
  }

  return (
    <li className="discovery-step" data-state={status} onPointerEnter={(event) => {
      if (event.pointerType === "mouse" && (step.query || step.detail)) setHovered(true);
    }} onPointerLeave={() => {
      setHovered(false);
      if (!pinned) setCopyState("");
    }} onBlur={(event) => {
      if (pinned && !event.currentTarget.contains(event.relatedTarget)) close();
    }} onKeyDown={(event) => {
      if (event.key === "Escape" && open) {
        event.stopPropagation();
        event.currentTarget.querySelector(".discovery-step-toggle")?.focus();
        close();
      }
    }}>
      <span className="discovery-step-marker" aria-hidden="true">
        {status === "running" ? <span className="discovery-step-spinner" /> :
          <Icon name={status === "complete" ? "check" : "x"} size={16} />}
      </span>
      {providerLogos[step.source] ? <img src={providerLogos[step.source]} alt="" width={17} height={17} /> :
        <Icon name="library" size={17} className="discovery-step-marker" />}
      <button type="button" className="discovery-step-toggle" aria-expanded={open} aria-controls={id}
        onClick={() => pinned ? close() : setPinned(true)}>
        <span className="discovery-step-text"><strong>{label}</strong><span>{preview}</span></span>
        <span className="discovery-step-count">{count}</span>
        <Icon name="chevronRight" size={14} className="discovery-step-marker" />
      </button>
      <div className="discovery-query" id={id} hidden={!open}>
        {step.detail && <p>{step.detail}</p>}
        {step.query && <>
          <div className="discovery-query-header">
            <span>{versions ? "arXiv IDs" : "Search query"}</span>
            <button type="button" aria-label="Copy search query" onClick={copyQuery}><Icon name="copy" size={15} /></button>
          </div>
          <code>{step.query}</code>
          {step.source === "Google Scholar" && status === "failed" && <a className="discovery-query-link"
            href={`https://scholar.google.com/scholar?q=${encodeURIComponent(step.query)}`} target="_blank" rel="noreferrer">
            Search on Google Scholar <Icon name="external" size={12} />
          </a>}
          {copyState && <p role="status">{copyState}</p>}
        </>}
      </div>
    </li>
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
