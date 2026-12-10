import { useEffect, useId, useRef, useState } from "react";
import DeleteConfirmation from "./DeleteConfirmation";
import Icon from "./Icons";
import { paperTitle } from "./paperActions";
import useApi from "./useApi";

const deletedDate = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

export function SidebarMore({ onOpenTrash }) {
  const menuId = useId();
  const menuRef = useRef(null);
  const [open, setOpen] = useState(false);

  function toggle(event) {
    event.preventDefault();
    const menu = menuRef.current;
    if (menu.matches(":popover-open")) {
      menu.hidePopover();
      return;
    }
    const trigger = event.currentTarget;
    const anchor = trigger.getBoundingClientRect();
    menu.showPopover({ source: trigger });
    menu.style.left = `${Math.max(8, Math.min(anchor.left, window.innerWidth - menu.offsetWidth - 8))}px`;
    menu.style.top = `${Math.max(8, Math.min(anchor.bottom + 6, window.innerHeight - menu.offsetHeight - 8))}px`;
    menu.querySelector("button").focus();
  }

  return (
    <>
      <button className="sidebar-nav-item" type="button" aria-label="More" title="More"
        aria-controls={menuId} aria-expanded={open} popoverTarget={menuId} onClick={toggle}>
        <Icon name="more" /><span>More</span>
      </button>
      <div className="chat-row-menu" id={menuId} ref={menuRef} popover="auto" aria-label="More options"
        onToggle={(event) => setOpen(event.currentTarget.matches(":popover-open"))}>
        <button type="button" onClick={() => { menuRef.current.hidePopover(); onOpenTrash(); }}>
          <Icon name="trash" />Trash
        </button>
      </div>
    </>
  );
}

export default function PaperTrash({ onClose, onRestored }) {
  const api = useApi();
  const dialogRef = useRef(null);
  const titleId = useId();
  const [papers, setPapers] = useState(null);
  const [selected, setSelected] = useState(null);
  const [confirming, setConfirming] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [feedback, setFeedback] = useState("");
  const [revision, setRevision] = useState(0);
  const selection = papers?.find((paper) => paper.id === selected);

  useEffect(() => {
    if (!dialogRef.current.open) dialogRef.current.showModal();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    api("/paper-trash", { signal: controller.signal }).then((result) => {
      if (controller.signal.aborted) return;
      setPapers(result.papers);
      setSelected((value) => result.papers.some((paper) => paper.id === value) ? value : null);
    }).catch((failure) => {
      if (!controller.signal.aborted) setError(failure.message);
    });
    return () => controller.abort();
  }, [api, revision]);

  function removeRow(id, message) {
    setPapers((current) => current.filter((paper) => paper.id !== id));
    setSelected(null);
    setFeedback(message);
  }

  async function restore() {
    if (!selection?.can_restore || busy) return;
    setBusy(true);
    setError("");
    setFeedback("");
    try {
      await api(`/paper-trash/${selection.id}/restore`, { method: "POST" });
      removeRow(selection.id, "Paper restored to Library.");
      onRestored();
    } catch (failure) {
      setError(failure.message);
      setRevision((value) => value + 1);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <dialog className="attach-paper-dialog paper-trash-dialog" ref={dialogRef} aria-labelledby={titleId} onClose={onClose}
        onCancel={(event) => { if (busy) event.preventDefault(); }}>
        <header className="chat-history-header paper-trash-header">
          <div><h2 id={titleId}>Trash</h2><p>Deleted papers can be restored for 30 days.</p></div>
          <button type="button" aria-label="Close Trash" disabled={busy} onClick={() => dialogRef.current.close()}>
            <Icon name="x" size={20} />
          </button>
        </header>
        <div className="chat-history-results" aria-busy={papers === null && !error}>
          {error && <p role="alert">{error}{" "}<button type="button" onClick={() => {
            setError(""); setRevision((value) => value + 1);
          }}>Refresh</button></p>}
          {feedback && <p role="status">{feedback}</p>}
          {!error && papers === null && <p role="status">Loading Trash…</p>}
          {papers?.length === 0 && <p>Trash is empty.</p>}
          {papers?.map((paper) => (
            <label key={paper.id} className="chat-history-thread attach-paper-choice" data-selected={paper.id === selected || undefined}>
              <input type="radio" name={titleId} aria-label={paperTitle(paper)} checked={paper.id === selected}
                disabled={busy} onChange={() => setSelected(paper.id)} />
              <span className="library-paper-details">
                <span className="library-paper-title" title={paperTitle(paper)}>{paperTitle(paper)}</span>
                <span className="library-paper-metadata">
                  {paper.can_restore ? <>Deleted <time dateTime={paper.deleted_at}>{deletedDate.format(new Date(paper.deleted_at))}</time></>
                    : "Permanent deletion pending"}
                </span>
              </span>
            </label>
          ))}
        </div>
        <footer className="attach-paper-footer">
          <button type="button" className="trash-permanent" disabled={!selection || busy}
            onClick={() => { setError(""); setFeedback(""); setConfirming(selection); }}>Delete permanently</button>
          <button type="button" className="primary-button" disabled={!selection?.can_restore || busy}
            onClick={restore}>{busy ? "Restoring…" : "Restore"}</button>
        </footer>
      </dialog>
      {confirming && <DeleteConfirmation title={`Permanently delete “${paperTitle(confirming)}”?`}
        description="This permanently deletes the paper and its indexed content. You won’t be able to restore it."
        confirmLabel="Delete permanently" onClose={() => setConfirming(null)}
        onConfirm={async () => {
          try {
            await api(`/paper-trash/${confirming.id}`, { method: "DELETE" });
          } catch (failure) {
            setRevision((value) => value + 1);
            throw failure;
          }
        }} onConfirmed={() => removeRow(confirming.id, "Paper permanently deleted.")} />}
    </>
  );
}
