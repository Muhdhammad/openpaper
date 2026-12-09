import { useEffect, useRef, useState } from "react";
import Icon from "./Icons";
import LibraryPaperText from "./LibraryPaperText";
import { paperMatchesQuery, paperTitle } from "./paperActions";
import { pendingPaperStatuses } from "./paperStatus";
import useApi from "./useApi";

const attachmentLimit = 100;

export default function AttachPapersDialog({ selectedPapers, onClose, onApply, onOpenLibrary }) {
  const api = useApi();
  const dialogRef = useRef(null);
  const [papers, setPapers] = useState(null);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const [query, setQuery] = useState("");
  const [draft, setDraft] = useState(() => selectedPapers.map((paper) => paper.id));

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog.open) dialog.showModal();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    let timer;
    async function refresh() {
      try {
        const library = await api("/paper-library", { signal: controller.signal });
        if (controller.signal.aborted) return;
        const ready = new Map();
        const unready = [];
        for (const paper of library.papers) {
          if (paper.status === "ready" && paper.document_id) ready.set(paper.document_id, paper);
          else unready.push(paper);
        }
        setPapers({ ready, unready });
        setDraft((current) => current.filter((id) => ready.has(id)));
        if (unready.some((paper) => pendingPaperStatuses.has(paper.status))) timer = setTimeout(refresh, 1500);
      } catch (failure) {
        if (!controller.signal.aborted) setError(failure.message);
      }
    }
    refresh();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [api, retry]);

  const search = query.trim().toLowerCase();
  const readyMatches = papers ? [...papers.ready.values()].filter((paper) => paperMatchesQuery(paper, search)) : [];
  const unreadyMatches = papers?.unready.filter((paper) => paperMatchesQuery(paper, search)) ?? [];
  const selected = new Set(draft);

  function apply() {
    const attached = draft.map((id) => ({ id, title: paperTitle(papers.ready.get(id)) }));
    dialogRef.current.close();
    onApply(attached);
  }

  return (
    <dialog className="attach-paper-dialog" ref={dialogRef} aria-label="Attach papers" onClose={onClose}>
      <header className="chat-history-header">
        <label className="chat-history-search">
          <Icon name="search" size={18} />
          <input type="search" aria-label="Search Library papers" placeholder="Search Library papers" value={query} onChange={(event) => setQuery(event.target.value)} autoFocus />
        </label>
        <button type="button" aria-label="Close attachment picker" onClick={() => dialogRef.current.close()}><Icon name="x" size={20} /></button>
      </header>
      <div className="chat-history-results" aria-busy={!papers && !error}>
        {error ? <p role="alert">{error} <button type="button" onClick={() => { setError(""); setRetry((value) => value + 1); }}>Retry</button></p>
          : !papers ? <p role="status">Loading Library…</p>
          : readyMatches.length === 0 && unreadyMatches.length === 0 ? <p role="status">{search ? "No matching papers." : "No papers in the Library."}</p>
          : <>{readyMatches.map((paper) => {
            const id = paper.document_id;
            const checked = selected.has(id);
            const title = paperTitle(paper);
            return <label key={id} className="chat-history-thread attach-paper-choice" data-selected={checked || undefined}>
              <input type="checkbox" aria-label={title} checked={checked} disabled={!checked && draft.length >= attachmentLimit} onChange={() => {
                setDraft((current) => checked ? current.filter((value) => value !== id) : [...current, id]);
              }} />
              <LibraryPaperText paper={paper} title={title} />
            </label>;
          })}
          {unreadyMatches.length > 0 && <>
            <h2 className="chat-history-section-title attach-paper-unready-heading">Unready papers</h2>
            {unreadyMatches.map((paper) => {
              const title = paperTitle(paper);
              return <label key={paper.id} className="chat-history-thread attach-paper-choice attach-paper-unready">
                <input type="checkbox" aria-label={title} disabled />
                <LibraryPaperText paper={paper} title={title} />
              </label>;
            })}
          </>}
          </>}
      </div>
      <footer className="attach-paper-footer">
        <button type="button" onClick={() => { dialogRef.current.close(); onOpenLibrary(); }}>Open Library</button>
        {draft.length > 0 && <button type="button" onClick={() => setDraft([])}>Clear selection</button>}
        <button className="primary-button" type="button" disabled={!papers || Boolean(error)} onClick={apply}>
          {draft.length ? `Attach ${draft.length} ${draft.length === 1 ? "paper" : "papers"}` : "Done"}
        </button>
      </footer>
    </dialog>
  );
}
