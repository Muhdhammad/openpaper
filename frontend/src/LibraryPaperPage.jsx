import { useEffect, useState } from "react";
import Icon from "./Icons";
import { paperSource, paperTitle, usePaperActions } from "./paperActions";
import useApi from "./useApi";

const publicationDate = new Intl.DateTimeFormat(undefined, { dateStyle: "long", timeZone: "UTC" });

export default function LibraryPaperPage({ paperId, onBack, onChat }) {
  const api = useApi();
  const [paper, setPaper] = useState(null);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    api(`/paper-library/${encodeURIComponent(paperId)}`, { signal: controller.signal }).then(setPaper).catch((failure) => {
      if (!controller.signal.aborted) setError(failure.message);
    });
    return () => controller.abort();
  }, [api, paperId, retry]);

  return (
    <div className="library-paper-page">
      <div className="library-paper-page-content">
        <button className="paper-page-back" type="button" onClick={onBack}><Icon name="chevronDown" size={15} />Library</button>
        {paper ? <PaperDetails paper={paper} onChat={onChat} /> : error ? (
          <div className="inline-error" role="alert"><span>{error}</span><button type="button" onClick={() => { setError(""); setRetry((value) => value + 1); }}>Retry</button></div>
        ) : <p className="paper-page-muted" role="status">Loading paper…</p>}
      </div>
    </div>
  );
}

function PaperDetails({ paper, onChat }) {
  const [feedback, setFeedback] = useState(null);
  const { copy, copyCitation, viewUploadedPdf, openingPdf } = usePaperActions(paper, (text, error = false) => setFeedback({ text, error }));
  const title = paperTitle(paper);
  const authors = paper.authors ?? [];
  const authorLine = authors.slice(0, 5).join(", ") + (authors.length > 5 ? ` +${authors.length - 5}` : "");
  const venue = paper.venue || paper.publisher || (paper.arxiv_id ? "arXiv" : null);
  const date = new Date(paper.first_submitted || "");
  const published = Number.isNaN(date.getTime()) ? paper.year : publicationDate.format(date);
  const source = paperSource(paper);
  const hasOpenAccess = Boolean(paper.pdf_url || paper.open_full_text_url);
  const link = source || window.location.href;

  async function share() {
    if (!navigator.share) return copy(link, "Link");
    try {
      await navigator.share({ title, url: link });
    } catch (failure) {
      if (failure.name !== "AbortError") setFeedback({ text: "Could not share this paper.", error: true });
    }
  }

  return (
    <article className="paper-page-details">
      <h1>{title}</h1>
      {venue && <p className="paper-page-venue"><Icon name="document" />{venue}</p>}
      {(published || hasOpenAccess) && <p className="paper-page-venue paper-page-muted">
        {published && <span>Published {published}</span>}
        {hasOpenAccess && <span className="paper-page-open-access">Open access</span>}
      </p>}
      {authorLine && <p>{authorLine}</p>}
      {source && <div className="paper-page-source">
        {paper.doi && <button type="button" onClick={() => copy(paper.doi, "DOI")} aria-label={`Copy DOI ${paper.doi}`}>DOI {paper.doi}<Icon name="copy" size={14} /></button>}
        <a href={source} target="_blank" rel="noreferrer">{paper.doi ? "View publisher version" : "View source"}<Icon name="external" size={14} /></a>
      </div>}
      <div className="paper-page-citations"><span className="paper-page-muted">Citations</span><strong>{paper.citation_count?.toLocaleString() ?? "Unavailable"}</strong></div>
      <div className="paper-page-actions">
        <button className="paper-page-chat" type="button" disabled={paper.status !== "ready" || !paper.document_id} onClick={() => onChat(paper, title)}><Icon name="message" />AI Chat</button>
        {paper.pdf_url ? <a href={paper.pdf_url} target="_blank" rel="noreferrer"><Icon name="file" />View PDF</a>
          : paper.document_id ? <button type="button" disabled={paper.status === "deleted" || openingPdf} onClick={viewUploadedPdf}><Icon name="file" />View PDF</button>
            : paper.open_full_text_url && <a href={paper.open_full_text_url} target="_blank" rel="noreferrer"><Icon name="external" />Read full text</a>}
        <button type="button" onClick={copyCitation}><Icon name="copy" />Cite</button>
        <button className="paper-page-action-plain" type="button" onClick={() => copy(link, "Link")}><Icon name="external" />Copy link</button>
        <button className="paper-page-action-plain" type="button" onClick={share}><Icon name="share" />Share</button>
      </div>
      {feedback && <p className="library-action-feedback" role={feedback.error ? "alert" : "status"}>{feedback.text}</p>}
      <div className="paper-page-body">
        <section><h2>TL;DR</h2><p>Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua.</p></section>
        {paper.abstract && <section><h2>Abstract</h2><p>{paper.abstract}</p></section>}
      </div>
    </article>
  );
}
