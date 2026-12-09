import { useEffect, useId, useRef, useState } from "react";
import Icon from "./Icons";
import PaperCard from "./PaperCard";

export default function PublicationPanel({
  run, openInitially, onClose, onApprove, onBookmark, onRetry,
  usingSelection, onUseSelection, importsEnabled, importLimit = 20, researchEnabled,
}) {
  const dialogRef = useRef(null);
  const triggerRef = useRef(null);
  const titleId = useId();
  const [draft, setDraft] = useState([]);
  const [confirming, setConfirming] = useState(false);
  const [pending, setPending] = useState(null);
  const [error, setError] = useState("");
  const shownIds = new Set(run.selection_ids ?? run.papers.filter((paper) => paper.selected).map((paper) => paper.id));
  const awaiting = ["awaiting_selection", "complete"].includes(run.status) && !shownIds.size &&
    run.papers.some((paper) => !paper.from_library);
  const shown = run.papers.filter((paper) => shownIds.has(paper.id));
  const library = run.papers.filter((paper) => paper.from_library);
  const hasApproved = shown.some((paper) => paper.selected);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (openInitially && !dialog.open) dialog.showModal();
  }, [openInitially]);

  function toggle(id) {
    setDraft((current) => current.includes(id) ? current.filter((item) => item !== id) : [...current, id]);
  }

  async function confirm(event) {
    event.preventDefault();
    setConfirming(true);
    setError("");
    try {
      await onApprove(draft);
      dialogRef.current?.close();
    } catch (failure) {
      setError(failure.message);
    } finally {
      setConfirming(false);
    }
  }

  async function paperAction(id, action) {
    setPending(id);
    setError("");
    try {
      await action();
    } catch (failure) {
      setError(failure.message);
    } finally {
      setPending(null);
    }
  }

  function card(paper, selection) {
    return <PaperCard key={paper.id} paper={paper} selection={selection} importsEnabled={importsEnabled}
      busy={Boolean(pending) || confirming} onBookmark={paper.from_library ? undefined : () => paperAction(paper.id, () => onBookmark(paper))}
      onRetry={() => paperAction(paper.id, () => onRetry(paper.import_id))} />;
  }

  return (
    <section className="discovery-results" aria-label="Discovered papers">
      <div className="discovery-bar">
        <button type="button" className="discovery-trigger" ref={triggerRef} aria-haspopup="dialog"
          onClick={() => { setError(""); dialogRef.current.showModal(); }}>
          <span className="discovery-trigger-icon"><Icon name="layers" size={19} /></span>
          <span><strong>Discovered papers</strong><small>{run.papers.length} found{shown.length > 0 ? ` · ${shown.length} selected` : ""}</small></span>
          <span className="discovery-trigger-action">{shown.length ? "View all" : "Review papers"}<Icon name="external" size={15} /></span>
        </button>
        {hasApproved && <label className="discovery-scope"><input type="checkbox" checked={usingSelection}
          onChange={(event) => onUseSelection(event.target.checked)} /> Use selection for questions</label>}
      </div>
      {error && !awaiting && <p className="discovery-inline-error" role="alert">{error}</p>}
      {(library.length > 0 || shown.length > 0) && <div className="paper-card-list">
        {[...library, ...shown.filter((paper) => !paper.from_library)].map((paper) => card(paper))}
      </div>}
      <dialog className="paper-picker" ref={dialogRef} aria-labelledby={titleId} onClose={() => {
        onClose();
        triggerRef.current?.focus({ preventScroll: true });
      }} onClick={(event) => { if (event.target === event.currentTarget) event.currentTarget.close(); }}>
        <form className="paper-picker-layout" onSubmit={confirm}>
          <header className="paper-picker-header">
            <div><h2 id={titleId}>Discovered papers</h2>
              <p>{run.papers.length} results{awaiting ? " · Choose the papers to show in chat" : ""}</p></div>
            <button type="button" className="paper-picker-close" aria-label="Minimize paper picker"
              onClick={() => dialogRef.current.close()}><Icon name="x" size={20} /></button>
          </header>
          <div className="paper-picker-scroll">
            {(run.filters || run.discovery_gaps?.length > 0) && <details className="paper-search-limits">
              <summary>Search details</summary>
              {run.filters && <p>{run.filters.date_basis === "first_submission" ? "First arXiv submission" : "Publication year"} · {run.filters.start_year || "Any year"}–{run.filters.end_year || "present"}</p>}
              {run.discovery_gaps?.length > 0 && <ul>{run.discovery_gaps.map((gap, index) => <li key={index}>{gap}</li>)}</ul>}
            </details>}
            <div className="paper-card-list">
              {run.papers.map((paper) => card(paper, paper.from_library ? undefined : {
                checked: awaiting ? draft.includes(paper.id) : shownIds.has(paper.id),
                disabled: !awaiting || confirming || (!draft.includes(paper.id) && draft.length >= importLimit),
                onChange: () => toggle(paper.id),
              }))}
            </div>
          </div>
          <footer className="paper-picker-footer">
            {error && <p className="discovery-inline-error" role="alert">{error}</p>}
            <div>
              <span>{awaiting ? `${draft.length} selected` : `${shown.length + library.length} shown in chat`}
                {awaiting && importsEnabled && <small>Selected or bookmarked papers with a verified arXiv PDF are queued for ingestion.</small>}
              </span>
              {awaiting ? <button type="submit" className="primary-button" disabled={!draft.length || !researchEnabled || confirming || Boolean(pending)}>
                {confirming ? "Saving…" : "Show in chat"}
              </button> : <button type="button" className="primary-button" onClick={() => dialogRef.current.close()}>Done</button>}
            </div>
          </footer>
        </form>
      </dialog>
    </section>
  );
}
