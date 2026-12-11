import { useEffect, useId, useRef, useState } from "react";
import Icon from "./Icons";
import DeleteConfirmation from "./DeleteConfirmation";
import { usePaperActions } from "./paperActions";
import { pendingPaperStatuses } from "./paperStatus";
import useApi from "./useApi";

export default function LibraryPaperMenu({ paper, title, saved, href, onView, onBookmark, onRemoved, onMetadataFilled, onFeedback }) {
  const api = useApi();
  const menuId = useId();
  const triggerRef = useRef(null);
  const menuRef = useRef(null);
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const { copyCitation, viewUploadedPdf, openingPdf } = usePaperActions(paper, onFeedback);
  const bookmarked = Boolean(paper.bookmark_id);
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

  async function toggleBookmark() {
    closeMenu();
    setBusy(true);
    try {
      if (bookmarked) {
        await api(`/paper-library/bookmarks/${paper.bookmark_id}`, { method: "DELETE" });
        onBookmark(paper, null);
      } else {
        const { id } = await api(`/paper-library/${paper.id}/bookmark`, { method: "PUT" });
        onBookmark(paper, id);
      }
      onFeedback(bookmarked ? "Removed from Saved." : "Paper saved.");
    } catch (failure) {
      onFeedback(failure.message, true);
    } finally {
      setBusy(false);
    }
  }

  async function removePaper() {
    await api(`/documents/${paper.document_id}`, { method: "DELETE" });
  }

  async function fillMetadata() {
    closeMenu();
    setBusy(true);
    onFeedback("Looking up paper metadata…");
    try {
      const { status } = await api(`/paper-library/${paper.document_id}/metadata`, { method: "POST" });
      if (status === "updated") {
        onMetadataFilled();
        onFeedback("Paper metadata updated.");
      } else {
        onFeedback(status === "no_match" ? "No reliable metadata match found." : "No new metadata found.");
      }
    } catch (failure) {
      onFeedback(failure.message, true);
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <button className="library-paper-more" type="button" ref={triggerRef} title="Paper actions"
        aria-label={`Actions for ${title}`} aria-controls={menuId} aria-expanded={open} disabled={busy || openingPdf}
        popoverTarget={menuId} onClick={toggleMenu}>
        <Icon name="more" size={18} />
      </button>
      <div className="chat-row-menu library-paper-menu" ref={menuRef} id={menuId} popover="auto" role="group"
        aria-label={`Actions for ${title}`} onToggle={(event) => setOpen(event.currentTarget.matches(":popover-open"))}>
        <a href={href} onClick={(event) => {
          if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
          event.preventDefault();
          closeMenu();
          onView(paper.id);
        }}><Icon name="document" />View paper</a>
        {paper.pdf_url ? <a href={paper.pdf_url} target="_blank" rel="noreferrer" onClick={closeMenu}><Icon name="file" />View PDF</a>
          : paper.document_id && paper.status !== "deleted" ? <button type="button" onClick={() => { closeMenu(); viewUploadedPdf(); }}><Icon name="file" />View PDF</button>
            : paper.open_full_text_url && <a href={paper.open_full_text_url} target="_blank" rel="noreferrer" onClick={closeMenu}><Icon name="external" />Read full text</a>}
        <button type="button" onClick={() => { closeMenu(); copyCitation(); }}><Icon name="copy" />Copy citation</button>
        {paper.document_id && paper.status === "ready" && <button type="button" onClick={fillMetadata}>
          <Icon name="search" />Fill metadata
        </button>}
        <button type="button" onClick={toggleBookmark}><Icon name={bookmarked ? "bookmarkFilled" : "bookmark"} />{bookmarked ? "Remove from Saved" : "Save paper"}</button>
        {canDelete && <>
          <hr />
          <button type="button" data-action="delete" disabled={pendingPaperStatuses.has(paper.status)}
            onClick={() => { closeMenu(); setConfirmDelete(true); }}>
            <Icon name="trash" />Delete from Library
          </button>
        </>}
      </div>
      {confirmDelete && <DeleteConfirmation title={`Delete “${title}”?`}
        description="You can restore this paper from Trash for 30 days. After that, it will be permanently deleted."
        onClose={() => { setConfirmDelete(false); triggerRef.current?.focus(); }}
        onConfirm={async () => {
          await removePaper();
          onFeedback("Paper moved to Trash.");
        }} onConfirmed={() => onRemoved(paper)} />}
    </>
  );
}
