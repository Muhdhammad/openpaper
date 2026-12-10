import { useEffect, useId, useRef, useState } from "react";

export default function DeleteConfirmation({ title, description, onClose, onConfirm, onConfirmed, confirmLabel = "Delete" }) {
  const dialogRef = useRef(null);
  const titleId = useId();
  const descriptionId = useId();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!dialogRef.current.open) dialogRef.current.showModal();
  }, []);

  async function submit(event) {
    event.preventDefault();
    if (busy) return;
    setBusy(true);
    setError("");
    try {
      await onConfirm();
      dialogRef.current.close();
      onConfirmed?.();
    } catch (failure) {
      setError(failure.message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <dialog className="chat-edit-dialog delete-confirmation" ref={dialogRef} aria-labelledby={titleId}
      aria-describedby={descriptionId} onClose={onClose} onCancel={(event) => { if (busy) event.preventDefault(); }}>
      <form onSubmit={submit}>
        <h2 id={titleId}>{title}</h2>
        <p id={descriptionId}>{description}</p>
        {error && <p className="chat-edit-error" role="alert">{error}</p>}
        <div className="chat-edit-actions">
          <button type="button" onClick={() => dialogRef.current.close()} disabled={busy} autoFocus>Cancel</button>
          <button type="submit" data-action="delete" disabled={busy}>{busy ? "Deleting…" : confirmLabel}</button>
        </div>
      </form>
    </dialog>
  );
}
