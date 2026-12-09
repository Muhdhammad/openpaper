import { useState } from "react";
import Icon from "./Icons";
import { pendingPaperStatuses } from "./paperStatus";

const statusLabels = {
  queued: "Queued", acquiring: "Downloading", ingesting: "Indexing", processing: "Indexing",
  retrying: "Retrying", ready: "Ready", failed: "Failed", deleted: "Removed from library",
};

export default function PaperCard({ paper, selection, onBookmark, onRetry, onDelete, busy, importsEnabled = true }) {
  const [expanded, setExpanded] = useState(false);
  const title = paper.title || paper.file_name;
  const authors = paper.authors ?? [];
  const year = paper.year || paper.first_submitted?.slice(0, 4);
  const summary = paper.abstract || paper.indexed_stats?.summary;
  const status = statusLabels[paper.status];
  const progress = pendingPaperStatuses.has(paper.status) && paper.progress > 0 ? ` · ${paper.progress}%` : "";
  const bookmarkLabel = paper.bookmark_id ? "Remove bookmark" : "Bookmark paper";

  return (
    <article className="paper-card" data-checked={selection?.checked || undefined}>
      <div className="paper-card-heading">
        {selection && <input type="checkbox" aria-label={`Select ${title}`} checked={selection.checked}
          disabled={selection.disabled} onChange={selection.onChange} />}
        <div>
          <h3>{title}</h3>
          {authors.length > 0 && <p className="paper-card-authors">
            {expanded || authors.length <= 4 ? authors.join(", ") : `${authors.slice(0, 4).join(", ")} et al.`}
          </p>}
          {(year || paper.origins?.length > 0 || paper.file_name) && <p className="paper-card-venue">
            {[paper.origins?.join(" · ") || (paper.arxiv_id ? "arXiv" : paper.file_name ? "PDF upload" : ""), year].filter(Boolean).join(" · ")}
          </p>}
        </div>
      </div>
      {summary && <div className="paper-card-summary">
        <p>{expanded || summary.length <= 175 ? summary : `${summary.slice(0, 175).trimEnd()}…`}</p>
        {summary.length > 175 && <button type="button" className="paper-more" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
          <Icon name="chevronDown" size={13} />{expanded ? "Show less" : "Show more"}
        </button>}
      </div>}
      <footer className="paper-card-footer">
        <div className="paper-card-facts">
          {"citation_count" in paper && <span title={paper.citation_source ? `Citation count from ${paper.citation_source}` : undefined}>
            <Icon name="message" size={13} />
            {paper.citation_count == null ? "Citation count unavailable" : `Cited by ${paper.citation_count.toLocaleString()}`}
          </span>}
          {status ? <span className="paper-card-status" data-status={paper.status}><i />{status}{progress}</span>
            : paper.importable === false ? <span>PDF unavailable</span>
              : !importsEnabled && paper.importable ? <span>Imports disabled</span> : null}
          {paper.status === "failed" && onRetry && paper.import_id && importsEnabled &&
            <button className="paper-retry" type="button" disabled={busy} onClick={onRetry}>Retry import</button>}
        </div>
        <div className="paper-card-actions">
          {paper.from_library && <a href={`?view=library&paper=${encodeURIComponent(paper.document_id)}`}
            target="_blank" rel="noreferrer" aria-label={`Open ${title} in Library`} title="Open in Library"><Icon name="external" /></a>}
          {!paper.from_library && paper.abstract_url && <a href={paper.abstract_url} target="_blank" rel="noreferrer"
            aria-label={`View source for ${title}`} title="View source"><Icon name="external" /></a>}
          {onBookmark && <button type="button" onClick={onBookmark} disabled={busy}
            aria-pressed={Boolean(paper.bookmark_id)} aria-label={`${bookmarkLabel}: ${title}`} title={bookmarkLabel}>
            <Icon name={paper.bookmark_id ? "bookmarkFilled" : "bookmark"} />
          </button>}
          {onDelete && <button type="button" onClick={onDelete} disabled={busy || pendingPaperStatuses.has(paper.status)}
            aria-label={`Delete ${title}`} title="Delete paper"><Icon name="trash" /></button>}
        </div>
      </footer>
      {paper.status === "failed" && paper.message && <p className="paper-card-error">{paper.message}</p>}
    </article>
  );
}
