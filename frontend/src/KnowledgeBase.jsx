import { useEffect, useMemo, useRef, useState } from "react";
import Icon from "./Icons";
import useApi from "./useApi";

const activeStatuses = new Set(["queued", "processing", "retrying"]);

/** Display durable private papers/jobs; reloading does not lose processing state. */
export default function KnowledgeBase({ onMenu }) {
  const api = useApi();
  const [documents, setDocuments] = useState([]);
  const [jobs, setJobs] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [deleting, setDeleting] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [refreshVersion, setRefreshVersion] = useState(0);
  const [query, setQuery] = useState("");
  const fileInputRef = useRef(null);

  useEffect(() => {
    let live = true;
    let timer;
    const controller = new AbortController();
    async function refresh() {
      let delay = 10000;
      try {
        const [library, queue] = await Promise.all([
          api("/documents", { signal: controller.signal }),
          api("/ingestion-jobs", { signal: controller.signal }),
        ]);
        if (live) {
          setDocuments(library.documents);
          setJobs(queue.jobs);
          if (queue.jobs.some((job) => activeStatuses.has(job.status))) delay = 1500;
        }
      } catch (failure) {
        if (live && failure.name !== "AbortError") setError(failure.message);
      } finally {
        if (live) { setLoading(false); timer = setTimeout(refresh, delay); }
      }
    }
    refresh();
    return () => { live = false; controller.abort(); clearTimeout(timer); };
  }, [api, refreshVersion]);

  const filteredDocuments = useMemo(
    () => documents.filter((paper) => paper.file_name.toLowerCase().includes(query.toLowerCase())),
    [documents, query],
  );
  const visibleJobs = jobs.filter((job) => activeStatuses.has(job.status));
  const latestFinished = jobs.find((job) => !activeStatuses.has(job.status) && documents.some((paper) => paper.id === job.document_id));
  if (latestFinished) visibleJobs.push(latestFinished);

  /** Delete an opaque owned document ID, so duplicate filenames remain independent. */
  async function deleteDocument(paper) {
    if (!window.confirm(`Delete "${paper.file_name}" from your library?`)) return;
    setDeleting(paper.id);
    setError("");
    try {
      await api(`/documents/${paper.id}`, { method: "DELETE" });
      setRefreshVersion((value) => value + 1);
    } catch (failure) {
      setError(failure.message);
    } finally {
      setDeleting(null);
    }
  }

  /** Acceptance is quick; extraction continues through the durable worker queue. */
  async function uploadPaper(event) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    setUploading(true);
    setError("");
    try {
      await api("/documents/upload", { method: "POST", body: form });
      setRefreshVersion((value) => value + 1);
    } catch (failure) {
      setError(failure.message);
    } finally {
      setUploading(false);
    }
  }

  return (
    <div className="library-page">
      <header className="workspace-header library-header">
        <button className="mobile-menu-button" onClick={onMenu} aria-label="Open navigation"><Icon name="menu" /></button>
        <div className="workspace-title"><strong>Paper Library</strong><span>{documents.filter((paper) => paper.status === "ready").length} ready papers</span></div>
      </header>
      <section className="library-content">
        <div className="library-title-row">
          <div><h1>Paper Library</h1><p>Add papers to your private library. Ready papers remain available while others process.</p></div>
          <button className="primary-button" onClick={() => fileInputRef.current?.click()} disabled={uploading}><Icon name="upload" />{uploading ? "Uploading…" : "Add paper"}</button>
          <input ref={fileInputRef} type="file" accept="application/pdf,.pdf" hidden onChange={uploadPaper} />
        </div>
        {visibleJobs.map((job) => (
          <div className={`ingestion-card ${job.status === "failed" ? "failed" : ""}`} key={job.job_id}>
            <div className="ingestion-icon"><Icon name={activeStatuses.has(job.status) ? "sparkle" : "file"} /></div>
            <div className="ingestion-copy"><strong>{job.file_name}</strong><span>{job.message}</span><div className="progress-track"><div style={{ width: `${job.progress || 0}%` }} /></div></div>
            <span className="progress-value">{Math.round(job.progress || 0)}%</span>
          </div>
        ))}
        {error && <div className="inline-error" role="alert"><span>{error}</span><button onClick={() => { setError(""); setRefreshVersion((value) => value + 1); }}>Retry</button></div>}
        <div className="library-toolbar">
          <label className="library-search"><Icon name="search" /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Search papers…" /></label>
          <div className="library-stats"><span>{filteredDocuments.length} papers</span></div>
        </div>
        <div className="document-table">
          <div className="document-table-head"><span>Paper</span><span>Status</span><span>Source</span><span /></div>
          {loading ? <LibrarySkeleton /> : filteredDocuments.length === 0 ? (
            <div className="library-empty"><div><Icon name="layers" size={20} /></div><strong>{query ? "No matching papers" : "Your library is empty"}</strong><p>{query ? "Try another search term." : "Add a PDF to begin asking grounded research questions."}</p></div>
          ) : filteredDocuments.map((paper) => (
            <div className="document-row" key={paper.id}>
              <div className="document-name"><span className="document-icon"><Icon name="file" /></span><div><strong>{paper.file_name}</strong><span>Private PDF document</span></div></div>
              <span className="indexed-status" style={paper.status === "ready" ? undefined : { color: paper.status === "failed" ? "#e87070" : "#d3ac58" }}><i />{paper.status === "ready" ? "Ready" : paper.status === "failed" ? "Failed" : "Processing…"}</span>
              <span className="document-source">Upload</span>
              <div className="document-actions"><button className="delete-action" disabled={deleting === paper.id || activeStatuses.has(paper.status)} onClick={() => deleteDocument(paper)} title="Delete paper"><Icon name="trash" /></button></div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}

function LibrarySkeleton() {
  return <>{[1, 2, 3].map((item) => <div className="document-row skeleton-row" key={item}><span /><span /><span /><span /></div>)}</>;
}
