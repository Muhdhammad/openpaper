import { useEffect, useMemo, useRef, useState } from "react";
import Icon from "./Icons";
import PaperCard from "./PaperCard";
import { pendingPaperStatuses } from "./paperStatus";
import useApi from "./useApi";

/** Display durable private papers/jobs; reloading does not lose processing state. */
export default function KnowledgeBase({ onMenu, onUnbookmark, importsEnabled }) {
  const api = useApi();
  const [documents, setDocuments] = useState([]);
  const [saved, setSaved] = useState([]);
  const [jobs, setJobs] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [busyPaper, setBusyPaper] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [refreshVersion, setRefreshVersion] = useState(0);
  const [query, setQuery] = useState("");
  const [section, setSection] = useState("all");
  const fileInputRef = useRef(null);

  useEffect(() => {
    let live = true;
    let timer;
    const controller = new AbortController();
    async function refresh() {
      let delay = 10000;
      try {
        const [library, queue] = await Promise.all([
          api("/paper-library", { signal: controller.signal }),
          api("/ingestion-jobs", { signal: controller.signal }),
        ]);
        if (live) {
          setDocuments(library.papers);
          setSaved(library.saved);
          setJobs(queue.jobs);
          if ([...library.papers, ...library.saved].some((paper) => pendingPaperStatuses.has(paper.status))) delay = 1500;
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

  const jobsByDocument = useMemo(() => new Map(jobs.slice().reverse().map((job) => [job.document_id, job])), [jobs]);
  const search = query.trim().toLowerCase();
  const readyCount = documents.filter((paper) => paper.status === "ready").length;
  const visiblePapers = (section === "saved" ? saved : documents).filter((paper) =>
    [paper.title, paper.file_name, paper.arxiv_id, ...(paper.authors ?? [])].some((value) => value?.toLowerCase().includes(search)));

  async function updatePaper(paper, path, method, onSuccess) {
    setBusyPaper(paper.id);
    setError("");
    try {
      await api(path, { method });
      onSuccess?.();
      setRefreshVersion((value) => value + 1);
    } catch (failure) {
      setError(failure.message);
    } finally {
      setBusyPaper(null);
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
      <section className="library-content">
        <div className="library-title-row">
          <div>
            <div className="library-heading">
              <button className="mobile-menu-button" type="button" onClick={onMenu} aria-label="Open navigation"><Icon name="menu" /></button>
              <h1>Paper Library</h1>
            </div>
            <p>Add papers to your private library. Ready papers remain available while others process.</p>
          </div>
          <button className="primary-button" onClick={() => fileInputRef.current?.click()} disabled={uploading}><Icon name="upload" />{uploading ? "Uploading…" : "Add paper"}</button>
          <input ref={fileInputRef} type="file" accept="application/pdf,.pdf" hidden onChange={uploadPaper} />
        </div>
        {error && <div className="inline-error" role="alert"><span>{error}</span><button onClick={() => { setError(""); setRefreshVersion((value) => value + 1); }}>Retry</button></div>}
        <div className="library-toolbar paper-library-toolbar">
          <div className="paper-library-switch" role="group" aria-label="Library section">
            <button type="button" aria-pressed={section === "all"} onClick={() => setSection("all")}>All papers</button>
            <button type="button" aria-pressed={section === "saved"} onClick={() => setSection("saved")}>
              <Icon name="bookmark" size={15} />Saved{saved.length > 0 && <span>{saved.length}</span>}
            </button>
          </div>
          <label className="library-search"><Icon name="search" /><input value={query} onChange={(event) => setQuery(event.target.value)}
            aria-label="Search papers" placeholder="Search papers…" /></label>
          {!loading && <span className="paper-library-ready">{readyCount} {readyCount === 1 ? "paper" : "papers"} ready</span>}
        </div>
        <div className="paper-card-list library-paper-list" aria-busy={loading}>
          {loading ? <LibrarySkeleton /> : visiblePapers.length === 0 ? (
            <div className="library-empty"><div><Icon name={section === "saved" ? "bookmark" : "layers"} size={20} /></div>
              <strong>{search ? "No matching papers" : section === "saved" ? "No saved papers" : "Your library is empty"}</strong>
              <p>{search ? "Try another search term." : section === "saved" ? "Bookmark papers from discovery to find them here." : "Upload a PDF or find papers in chat."}</p>
            </div>
          ) : visiblePapers.map((paper) => {
            const job = jobsByDocument.get(paper.document_id);
            const card = paper.import_id ? paper : { ...paper, progress: job?.progress, message: job?.message, indexed_stats: job?.result };
            return <PaperCard key={paper.id} paper={card} busy={busyPaper === paper.id} importsEnabled={importsEnabled}
              onBookmark={paper.bookmark_id ? () => updatePaper(paper, `/paper-library/bookmarks/${paper.bookmark_id}`, "DELETE", () => onUnbookmark(paper.bookmark_id)) : undefined}
              onRetry={paper.import_id ? () => updatePaper(paper, `/publication-imports/${paper.import_id}/retry`, "POST") : undefined}
              onDelete={section === "all" && paper.document_id ? () => {
                if (window.confirm(`Delete "${paper.title || paper.file_name}" from your library?`)) {
                  updatePaper(paper, `/documents/${paper.document_id}`, "DELETE");
                }
              } : undefined} />;
          })}
        </div>
      </section>
    </div>
  );
}

function LibrarySkeleton() {
  return <>{[1, 2, 3].map((item) => <div className="paper-card paper-card-skeleton" aria-hidden="true" key={item}><span /><span /><span /></div>)}</>;
}
