import { useEffect, useId, useRef, useState } from "react";
import Icon from "./Icons";
import { pendingPaperStatuses } from "./paperStatus";
import useApi from "./useApi";

export default function LibraryPaperMenu({ paper, title, saved, onRemoved, onFeedback }) {
  const api = useApi();
  const menuId = useId();
  const triggerRef = useRef(null);
  const menuRef = useRef(null);
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const source = paper.doi ? `https://doi.org/${encodeURIComponent(paper.doi).replaceAll("%2F", "/")}` : paper.abstract_url;
  const canRemoveSaved = saved && Boolean(paper.bookmark_id);
  const canDelete = !saved && Boolean(paper.document_id);

  useEffect(() => {
    if (!open) return;
    const menu = menuRef.current;
    function closeOnMove(event) {
      if (event.target !== menu && menu.matches(":popover-open")) menu.hidePopover();
    }
    window.addEventListener("resize", closeOnMove);
    window.addEventListener("scroll", closeOnMove, true);
    return () => {
      window.removeEventListener("resize", closeOnMove);
      window.removeEventListener("scroll", closeOnMove, true);
    };
  }, [open]);

  function toggleMenu(event) {
    event.preventDefault();
    const menu = menuRef.current;
    if (menu.matches(":popover-open")) { menu.hidePopover(); return; }
    const trigger = triggerRef.current;
    const anchor = trigger.getBoundingClientRect();
    menu.showPopover({ source: trigger });
    const gap = 8;
    menu.style.left = `${Math.max(gap, anchor.right - menu.offsetWidth)}px`;
    menu.style.top = `${Math.max(gap, Math.min(anchor.bottom + gap, window.innerHeight - menu.offsetHeight - gap))}px`;
    menu.querySelector("a, button:enabled")?.focus({ preventScroll: true });
  }

  function closeMenu() {
    menuRef.current.hidePopover();
    triggerRef.current.focus({ preventScroll: true });
  }

  async function copyCitation() {
    closeMenu();
    const authors = paper.authors?.join(", ");
    const year = paper.year || paper.first_submitted?.slice(0, 4) || "n.d.";
    const citationTitle = /[.!?]$/.test(title) ? title : `${title}.`;
    const citation = [authors && `${authors}.`, `(${year}).`, citationTitle,
      paper.venue || (paper.arxiv_id ? "arXiv" : null), source].filter(Boolean).join(" ");
    try {
      await navigator.clipboard.writeText(citation);
      onFeedback("Citation copied.");
    } catch {
      onFeedback("Could not copy the citation.", true);
    }
  }

  async function viewUploadedPdf() {
    closeMenu();
    const tab = window.open("about:blank", "_blank");
    if (!tab) { onFeedback("Allow pop-ups to open the PDF.", true); return; }
    tab.opener = null;
    setBusy(true);
    try {
      const pdf = await api(`/documents/${paper.document_id}/pdf`, { headers: { Accept: "application/pdf" } });
      if (tab.closed) return;
      const url = URL.createObjectURL(pdf);
      window.setTimeout(() => URL.revokeObjectURL(url), 60000);
      tab.location.replace(url);
    } catch (failure) {
      tab.close();
      onFeedback(failure.message, true);
    } finally {
      setBusy(false);
    }
  }

  async function removePaper() {
    closeMenu();
    if (canDelete && !window.confirm(`Delete “${title}” from your Library?`)) return;
    setBusy(true);
    try {
      const path = canRemoveSaved ? `/paper-library/bookmarks/${paper.bookmark_id}` : `/documents/${paper.document_id}`;
      await api(path, { method: "DELETE" });
      onRemoved(paper, canRemoveSaved);
      onFeedback(canRemoveSaved ? "Removed from Saved." : "Paper deleted from Library.");
    } catch (failure) {
      onFeedback(failure.message, true);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <button className="library-paper-more" type="button" ref={triggerRef} title="Paper actions"
        aria-label={`Actions for ${title}`} aria-controls={menuId} aria-expanded={open} disabled={busy}
        popoverTarget={menuId} onClick={toggleMenu}>
        <Icon name="more" size={18} />
      </button>
      <div className="chat-row-menu library-paper-menu" ref={menuRef} id={menuId} popover="auto" role="group"
        aria-label={`Actions for ${title}`} onToggle={(event) => setOpen(event.currentTarget.matches(":popover-open"))}>
        {source && <a href={source} target="_blank" rel="noreferrer" onClick={closeMenu}><Icon name="external" />View paper</a>}
        {paper.pdf_url ? <a href={paper.pdf_url} target="_blank" rel="noreferrer" onClick={closeMenu}><Icon name="file" />View PDF</a>
          : paper.document_id && <button type="button" onClick={viewUploadedPdf}><Icon name="file" />View PDF</button>}
        <button type="button" onClick={copyCitation}><Icon name="copy" />Copy citation</button>
        {(canRemoveSaved || canDelete) && <>
          <hr />
          <button type="button" data-action="delete" disabled={canDelete && pendingPaperStatuses.has(paper.status)} onClick={removePaper}>
            <Icon name={canRemoveSaved ? "bookmark" : "trash"} />{canRemoveSaved ? "Remove from Saved" : "Delete from Library"}
          </button>
        </>}
      </div>
    </>
  );
}
