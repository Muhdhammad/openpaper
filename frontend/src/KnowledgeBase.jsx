import { Fragment, useEffect, useRef, useState } from "react";
import blueMagnifier from "./assets/library-empty/blue-magnifier.svg";
import darkFile from "./assets/library-empty/dark-file.svg";
import greenDocument from "./assets/library-empty/green-document.svg";
import orangeFolder from "./assets/library-empty/orange-folder.svg";
import pinkDocument from "./assets/library-empty/pink-document.svg";
import yellowCloud from "./assets/library-empty/yellow-cloud.svg";
import yellowSparkle from "./assets/library-empty/yellow-sparkle.svg";
import metadataDot from "./assets/metadata-dot.svg";
import Icon from "./Icons";
import LibraryPaperMenu from "./LibraryPaperMenu";
import { pendingPaperStatuses } from "./paperStatus";
import { uploadPaper } from "./uploadPaper";
import useApi from "./useApi";

/** Display durable private papers/jobs; reloading does not lose processing state. */
export default function KnowledgeBase({ onMenu, onUnbookmark }) {
  const api = useApi();
  const [documents, setDocuments] = useState([]);
  const [saved, setSaved] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [actionFeedback, setActionFeedback] = useState(null);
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
        const library = await api("/paper-library", { signal: controller.signal });
        if (live) {
          setDocuments(library.papers);
          setSaved(library.saved);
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

  const search = query.trim().toLowerCase();
  const readyCount = documents.filter((paper) => paper.status === "ready").length;
  const visiblePapers = (section === "saved" ? saved : documents).filter((paper) =>
    [paper.title, paper.file_name, paper.arxiv_id, ...(paper.authors ?? [])].some((value) => value?.toLowerCase().includes(search)));

  function paperRemoved(paper, fromSaved) {
    if (fromSaved) {
      setSaved((current) => current.filter((row) => row.bookmark_id !== paper.bookmark_id));
      onUnbookmark(paper.bookmark_id);
    } else {
      setDocuments((current) => current.filter((row) => row.document_id !== paper.document_id));
    }
    setRefreshVersion((value) => value + 1);
  }

  /** Acceptance is quick; extraction continues through the durable worker queue. */
  async function handleUpload(event) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    setUploading(true);
    setError("");
    try {
      await uploadPaper(api, file);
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
              <span className="library-title" role="heading" aria-level={1}>Library</span>
            </div>
            <p>Add papers to your private library. Ready papers remain available while others process.</p>
          </div>
          <button className="primary-button" onClick={() => fileInputRef.current?.click()} disabled={uploading}><Icon name="upload" />{uploading ? "Uploading…" : "Add paper"}</button>
          <input ref={fileInputRef} type="file" accept="application/pdf,.pdf" hidden onChange={handleUpload} />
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
        {actionFeedback && <p className="library-action-feedback" role={actionFeedback.error ? "alert" : "status"}>{actionFeedback.text}</p>}
        <div className="paper-card-list library-paper-list" aria-busy={loading}>
          {loading ? <LibrarySkeleton /> : visiblePapers.length === 0 ? (
            <LibraryEmptyState searching={Boolean(search)} saved={section === "saved"} />
          ) : visiblePapers.map((paper) => <LibraryPaperRow key={paper.id} paper={paper} saved={section === "saved"}
            onRemoved={paperRemoved} onFeedback={(text, error = false) => setActionFeedback({ text, error })} />)}
        </div>
      </section>
    </div>
  );
}

const libraryDate = new Intl.DateTimeFormat(undefined, {
  month: "short", day: "numeric", hour: "numeric", minute: "2-digit",
});

function LibraryPaperRow({ paper, saved, onRemoved, onFeedback }) {
  const name = paper.title || paper.file_name;
  const title = name.replace(/\.pdf$/i, "") || name;
  const year = paper.year ?? paper.first_submitted?.slice(0, 4);
  const venue = paper.venue || (paper.arxiv_id ? "arXiv" : null);
  const citations = paper.citation_count;
  const timestamp = paper.created_at || paper.saved_at;
  const date = timestamp ? new Date(timestamp) : null;
  const metadata = [
    citations != null && <span key="citations"><strong>{citations.toLocaleString()}</strong> {citations === 1 ? "Citation" : "Citations"}</span>,
    year && <strong key="year">{year}</strong>,
    venue && <span key="venue">{venue}</span>,
    date && !Number.isNaN(date.getTime()) && (
      <time key="date" dateTime={timestamp} title={paper.created_at ? "Upload date" : "Saved date"}>
        {paper.created_at ? "" : "Saved "}{libraryDate.format(date)}
      </time>
    ),
  ].filter(Boolean);

  return (
    <article className="library-paper-row">
      <Icon name="document" size={21} />
      <div className="library-paper-details">
        <h2 title={title}>{title}</h2>
        {metadata.length > 0 && <p className="library-paper-metadata">
          {metadata.map((field, index) => <Fragment key={field.key}>
            {index > 0 && <img className="library-paper-dot" src={metadataDot} alt="" width={4} height={4} />}
            {field}
          </Fragment>)}
        </p>}
      </div>
      <LibraryPaperMenu paper={paper} title={title} saved={saved} onRemoved={onRemoved} onFeedback={onFeedback} />
    </article>
  );
}

function LibraryEmptyState({ searching, saved }) {
  return (
    <div className="library-empty">
      {searching ? <div><Icon name="search" size={20} /></div> : (
        <span className="library-empty-art" aria-hidden="true">
          <img className="library-empty-file" src={darkFile} alt="" />
          <img className="library-empty-folder" src={orangeFolder} alt="" />
          <img className="library-empty-magnifier" src={blueMagnifier} alt="" />
          <img className="library-empty-cloud" src={yellowCloud} alt="" />
          <img className="library-empty-sparkle" src={yellowSparkle} alt="" />
          <img className="library-empty-pink" src={pinkDocument} alt="" />
          <img className="library-empty-document" src={greenDocument} alt="" />
        </span>
      )}
      <strong>{searching ? "No matching papers" : saved ? "No saved paper" : "No paper available"}</strong>
      <p>{searching ? "Try another search term." : saved ? "Bookmark a paper from your search results to find it here." : "Upload a PDF or find papers in chat."}</p>
    </div>
  );
}

function LibrarySkeleton() {
  return <>{[1, 2, 3].map((item) => <div className="library-paper-row library-paper-skeleton" aria-hidden="true" key={item}><span /><span /></div>)}</>;
}
