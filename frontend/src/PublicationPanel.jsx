import { useEffect, useRef, useState } from "react";
import Icon from "./Icons";
import PaperCard from "./PaperCard";

const narrowResults = "(max-width: 1050px)";

function selectedIds(run) {
  return new Set(run.selection_ids ?? run.papers.filter((paper) => paper.selected).map((paper) => paper.id));
}

function visiblePapers(run) {
  const dismissed = new Set(run.dismissed_ids ?? []);
  return run.papers.filter((paper) => !dismissed.has(paper.id));
}

function usePaperActions(onBookmark, onRetry, onDismiss) {
  const [working, setWorking] = useState(false);
  const [error, setError] = useState("");

  async function perform(action) {
    setWorking(true);
    setError("");
    try {
      await action();
    } catch (failure) {
      setError(failure.message);
    } finally {
      setWorking(false);
    }
  }

  function actions(paper) {
    return {
      onBookmark: paper.from_library ? undefined : () => perform(() => onBookmark(paper)),
      onRetry: () => perform(() => onRetry(paper.import_id)),
      onDismiss: onDismiss && (() => perform(() => onDismiss(paper))),
    };
  }

  return { working, error, actions };
}

export function PublicationSummary({
  run, active, onOpen, onBookmark, onRetry, usingSelection, onUseSelection, importsEnabled, showTrigger,
}) {
  const { working, error, actions } = usePaperActions(onBookmark, onRetry);
  const selected = selectedIds(run);
  const papers = visiblePapers(run);
  const library = papers.filter((paper) => paper.from_library);
  const shown = papers.filter((paper) => !paper.from_library && selected.has(paper.id));
  const canUseSelection = run.papers.some((paper) => selected.has(paper.id) && paper.selected);
  if (!showTrigger && !canUseSelection && !error && !library.length && !shown.length) return null;
  return (
    <section className="discovery-results" aria-label="Discovered papers">
      {(showTrigger || canUseSelection) && <div className="discovery-bar">
        {showTrigger && <button type="button" className="discovery-trigger" aria-expanded={active}
          aria-controls={active ? "publication-results-panel" : undefined} onClick={onOpen}>
          <span className="discovery-trigger-icon"><Icon name="layers" size={19} /></span>
          <span><strong>Discovered papers</strong><small>{papers.length} results{shown.length > 0 ? " · " + shown.length + " selected" : ""}</small></span>
          <span className="discovery-trigger-action">{shown.length ? "View all" : "Review papers"}<Icon name="panel" size={15} /></span>
        </button>}
        {canUseSelection && <label className="discovery-scope">
          <input type="checkbox" checked={usingSelection} onChange={(event) => onUseSelection(event.target.checked)} />
          Use selection for questions
        </label>}
      </div>}
      {error && <p className="discovery-inline-error" role="alert">{error}</p>}
      {(library.length > 0 || shown.length > 0) && <div className="paper-card-list">
        {[...library, ...shown].map((paper) => <PaperCard key={paper.id} paper={paper} importsEnabled={importsEnabled}
          busy={working} {...actions(paper)} />)}
      </div>}
    </section>
  );
}

function AbstractCell({ abstract }) {
  const [open, setOpen] = useState(false);
  if (!abstract) return <span className="publication-unavailable">No abstract available</span>;
  const expandable = abstract.length > 130;
  return (
    <>
      <p className={expandable && !open ? "publication-abstract-clipped" : undefined}>{abstract}</p>
      {expandable && <button type="button" className="discovery-text-action" aria-expanded={open}
        onClick={() => setOpen(!open)}>{open ? "Show less" : "Show more"}</button>}
    </>
  );
}

export default function PublicationPanel({
  run, draft, onDraftChange, onClose, onApprove, onBookmark, onRetry, onDismiss,
  importsEnabled, importLimit = 20, researchEnabled,
}) {
  const rootRef = useRef(null);
  const [mobile, setMobile] = useState(() => window.matchMedia(narrowResults).matches);
  const [expanded, setExpanded] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [approvalError, setApprovalError] = useState("");
  const { working, error, actions } = usePaperActions(onBookmark, onRetry, onDismiss);
  const selected = selectedIds(run);
  const papers = visiblePapers(run);
  const eligibleIds = papers.filter((paper) => !paper.from_library).map((paper) => paper.id);
  const awaiting = ["awaiting_selection", "complete"].includes(run.status) && !selected.size && eligibleIds.length > 0;
  const chosen = new Set(draft.filter((id) => eligibleIds.includes(id)));
  const selectableCount = Math.min(importLimit, eligibleIds.length);
  const selectionCount = awaiting ? chosen.size : eligibleIds.filter((id) => selected.has(id)).length;
  const allSelected = selectableCount > 0 && selectionCount === selectableCount;
  const selectAllLabel = eligibleIds.length > selectableCount
    ? `Select up to ${selectableCount} papers` : "Select all papers";
  const busy = confirming || working;
  const expandLabel = expanded ? "Collapse" : "Expand";
  const Panel = mobile ? "dialog" : "aside";

  useEffect(() => {
    const query = window.matchMedia(narrowResults);
    const change = (event) => setMobile(event.matches);
    query.addEventListener("change", change);
    return () => query.removeEventListener("change", change);
  }, []);

  useEffect(() => {
    if (mobile && !rootRef.current.open) rootRef.current.showModal();
  }, [mobile]);

  async function confirm(event) {
    event.preventDefault();
    if (!awaiting || !chosen.size || busy || !researchEnabled) return;
    setConfirming(true);
    setApprovalError("");
    try {
      await onApprove([...chosen]);
    } catch (failure) {
      setApprovalError(failure.message);
    } finally {
      setConfirming(false);
    }
  }

  return (
    <Panel className="publication-panel" id="publication-results-panel" ref={rootRef} aria-label="Discovered papers"
      data-expanded={expanded || undefined}
      onCancel={mobile ? (event) => { event.preventDefault(); onClose(); } : undefined}
      onKeyDown={(event) => { if (!mobile && event.key === "Escape") onClose(); }}>
      <form className="publication-layout" onSubmit={confirm}>
        <header className="publication-header">
          {(run.filters || run.discovery_gaps?.length > 0) ? <details className="paper-search-limits">
            <summary id="publication-results-title">Search details</summary>
            {run.filters && <p>{run.filters.date_basis === "first_submission" ? "First arXiv submission" : "Publication year"} · {run.filters.start_year || "Any year"}–{run.filters.end_year || "present"}</p>}
            {run.discovery_gaps?.length > 0 && <ul>{run.discovery_gaps.map((gap, index) => <li key={index}>{gap}</li>)}</ul>}
          </details> : <span className="paper-search-limits" id="publication-results-title" tabIndex={-1}>Search details</span>}
          <div className="publication-header-actions">
            <button type="button" aria-label={expandLabel} data-tooltip={expandLabel} aria-expanded={expanded}
              aria-controls="publication-table" onClick={() => setExpanded(!expanded)}>
              <Icon name={expanded ? "collapse" : "expand"} size={18} />
            </button>
            <button type="button" aria-label="Close discovery results" title="Close results" onClick={onClose}><Icon name="x" size={18} /></button>
          </div>
        </header>
        <div className="publication-scroll">
          <table className="publication-table" id="publication-table">
            <thead><tr>
              <th scope="col"><div className="publication-paper-heading">
                <input type="checkbox" checked={allSelected} disabled={!awaiting || busy}
                  aria-label={allSelected ? "Clear paper selection" : selectAllLabel}
                  ref={(input) => { if (input) input.indeterminate = selectionCount > 0 && !allSelected; }}
                  onChange={() => onDraftChange(allSelected ? [] : [...new Set([...chosen, ...eligibleIds])].slice(0, selectableCount))} />
                <span>Papers ({papers.length})</span>
              </div></th>
              {expanded && <th scope="col">Abstract</th>}
            </tr></thead>
            <tbody>
              {papers.map((paper) => (
                <tr key={paper.id} data-selected={(awaiting ? chosen.has(paper.id) : selected.has(paper.id)) || undefined}>
                  <td>
                    <PaperCard paper={paper} compact busy={busy} importsEnabled={importsEnabled} {...actions(paper)}
                      selection={paper.from_library ? undefined : {
                        checked: awaiting ? chosen.has(paper.id) : selected.has(paper.id),
                        disabled: !awaiting || busy || (!chosen.has(paper.id) && chosen.size >= importLimit),
                        onChange: () => onDraftChange(chosen.has(paper.id)
                          ? [...chosen].filter((id) => id !== paper.id) : [...chosen, paper.id]),
                      }} />
                  </td>
                  {expanded && <td><AbstractCell abstract={paper.abstract} /></td>}
                </tr>
              ))}
              {!papers.length && <tr><td colSpan={expanded ? 2 : 1} className="publication-empty">No papers left in these results.</td></tr>}
            </tbody>
          </table>
        </div>
        {(awaiting || approvalError || error) && <footer className="publication-footer">
          {(approvalError || error) && <p className="discovery-inline-error" role="alert">{approvalError || error}</p>}
          {awaiting && <div>
            <span>{chosen.size} selected</span>
            <button type="submit" className="primary-button" disabled={!chosen.size || !researchEnabled || busy}>
              {confirming ? "Saving…" : "Show in chat"}
            </button>
          </div>}
        </footer>}
      </form>
    </Panel>
  );
}
