import { useEffect, useId, useRef, useState } from "react";
import Icon from "./Icons";

export default function ChatThreadActions({ thread, onAction }) {
  const triggerRef = useRef(null);
  const menuRef = useRef(null);
  const menuId = useId();
  const [open, setOpen] = useState(false);
  const [savingStar, setSavingStar] = useState(false);
  const [error, setError] = useState("");
  const actions = [
    ["share", "share", "Share conversation"],
    ["star", thread.starred ? "starFilled" : "star", thread.starred ? "Unstar" : "Star"],
    ["rename", "pencil", "Rename"],
    ["delete", "trash", "Delete"],
  ];

  useEffect(() => {
    if (!open) return;
    const menu = menuRef.current;
    function closeMenu(event) {
      if (event.target !== menu && menu.matches(":popover-open")) menu.hidePopover();
    }
    window.addEventListener("resize", closeMenu);
    document.addEventListener("scroll", closeMenu, true);
    return () => {
      window.removeEventListener("resize", closeMenu);
      document.removeEventListener("scroll", closeMenu, true);
    };
  }, [open]);

  function toggleMenu() {
    const menu = menuRef.current;
    if (menu.matches(":popover-open")) {
      menu.hidePopover();
      return;
    }
    setError("");
    const trigger = triggerRef.current;
    const anchor = trigger.getBoundingClientRect();
    trigger.focus({ preventScroll: true });
    menu.showPopover({ source: trigger });
    const gap = 8;
    const side = anchor.right + gap;
    const left = side + menu.offsetWidth <= window.innerWidth - gap ? side : anchor.right - menu.offsetWidth;
    const top = Math.min(anchor.top, window.innerHeight - menu.offsetHeight - gap);
    menu.style.left = `${Math.max(gap, left)}px`;
    menu.style.top = `${Math.max(gap, top)}px`;
    menu.querySelector("button")?.focus({ preventScroll: true });
  }

  async function chooseAction(action) {
    const menu = menuRef.current;
    if (action !== "star") {
      if (menu.matches(":popover-open")) menu.hidePopover();
      triggerRef.current.focus({ preventScroll: true });
      onAction(action, thread);
      return;
    }
    setSavingStar(true);
    setError("");
    try {
      await onAction(action, thread);
      if (menu.matches(":popover-open")) {
        menu.hidePopover();
        triggerRef.current.focus({ preventScroll: true });
      }
    } catch (failure) {
      setError(failure.message);
    } finally {
      setSavingStar(false);
    }
  }

  return (
    <>
      <button className="chat-row-more" type="button" ref={triggerRef} title="Conversation actions"
        aria-label={`Actions for ${thread.title}`} aria-expanded={open} aria-controls={menuId} popoverTarget={menuId}
        onClick={(event) => { event.preventDefault(); toggleMenu(); }}>
        <Icon name="more" size={18} />
      </button>
      <div className="chat-row-menu" id={menuId} ref={menuRef} popover="auto" role="group"
        aria-label={`Actions for ${thread.title}`} onToggle={(event) => setOpen(event.currentTarget.matches(":popover-open"))}>
        {actions.map(([action, icon, label]) => (
          <button type="button" key={action} data-action={action} disabled={savingStar} onClick={() => chooseAction(action)}>
            <Icon name={icon} />{label}
          </button>
        ))}
        {error && <p role="alert">{error}</p>}
      </div>
    </>
  );
}

export function ChatShareDialog({ dialogRef }) {
  const shareInput = useRef(null);
  const [feedback, setFeedback] = useState("");
  const shareText = "Nothing";

  async function copyShareText() {
    try {
      await navigator.clipboard.writeText(shareText);
      setFeedback("Copied");
    } catch {
      shareInput.current?.select();
      setFeedback("Copy failed. You can copy the selected text.");
    }
  }

  return (
    <dialog className="chat-share-dialog" ref={dialogRef} aria-labelledby="share-chat-title" onClose={() => setFeedback("")}>
      <div className="chat-share-header">
        <h2 id="share-chat-title">Share chat</h2>
        <button className="chat-share-trigger" type="button" aria-label="Close share dialog" onClick={() => dialogRef.current.close()}><Icon name="x" size={18} /></button>
      </div>
      <div className="chat-share-controls">
        <input ref={shareInput} type="text" value={shareText} readOnly aria-label="Share link" />
        <button type="button" onClick={copyShareText}><Icon name={feedback === "Copied" ? "check" : "copy"} />Copy</button>
      </div>
      <p className="chat-share-feedback" role="status">{feedback}</p>
    </dialog>
  );
}

export function ChatChangeDialog({ action, thread, onClose, onConfirm }) {
  const dialogRef = useRef(null);
  const titleId = useId();
  const [title, setTitle] = useState(thread.title);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const renaming = action === "rename";

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog.open) dialog.showModal();
  }, []);

  async function submit(event) {
    event.preventDefault();
    if (busy || (renaming && !title.trim())) return;
    setBusy(true);
    setError("");
    try {
      await onConfirm(action, thread.id, title.trim());
      dialogRef.current.close();
    } catch (failure) {
      setError(failure.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <dialog className="chat-edit-dialog" ref={dialogRef} aria-labelledby={titleId} onClose={onClose}
      onCancel={(event) => { if (busy) event.preventDefault(); }}>
      <form onSubmit={submit}>
        <h2 id={titleId}>{renaming ? "Rename conversation" : "Delete conversation?"}</h2>
        {renaming ? (
          <input type="text" value={title} onChange={(event) => setTitle(event.target.value)}
            maxLength={120} aria-label="Conversation title" required autoFocus disabled={busy} />
        ) : <p>This permanently deletes “{thread.title}”.</p>}
        {error && <p className="chat-edit-error" role="alert">{error}</p>}
        <div className="chat-edit-actions">
          <button type="button" onClick={() => dialogRef.current.close()} disabled={busy}>Cancel</button>
          <button type="submit" data-action={action} disabled={busy || (renaming && !title.trim())}>{renaming ? "Save" : "Delete"}</button>
        </div>
      </form>
    </dialog>
  );
}
