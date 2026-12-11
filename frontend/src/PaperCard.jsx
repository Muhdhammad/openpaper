import { useState } from "react";
import Icon from "./Icons";
import { paperSource } from "./paperActions";
import { pendingPaperStatuses } from "./paperStatus";

const statusLabels = {
  queued: "Queued", acquiring: "Downloading", ingesting: "Indexing", processing: "Indexing",
  retrying: "Retrying", ready: "Ready", failed: "Failed", deleted: "Removed from library",
};

export default function PaperCard({ paper, selection, onBookmark, onRetry, onDismiss, busy, importsEnabled = true, compact = false }) {
  const [expanded, setExpanded] = useState(false);
  const title = paper.title || paper.file_name;
  const authors = paper.authors ?? [];
  const year = paper.year || paper.first_submitted?.slice(0, 4);
  const summary = paper.abstract || paper.indexed_stats?.summary;
  const status = statusLabels[paper.status];
  const progress = pendingPaperStatuses.has(paper.status) && paper.progress > 0 ? ` · ${paper.progress}%` : "";
  const bookmarkLabel = paper.bookmark_id ? "Remove bookmark" : "Bookmark paper";
  const sourceUrl = paperSource(paper);
  const accessUrl = !paper.from_library && (paper.pdf_url || paper.open_full_text_url);
  const accessLabel = paper.pdf_url ? "View PDF" : "Read full text";
  const source = paper.from_library ? "In your Library" : paper.origins?.join(" · ") || (paper.arxiv_id ? "arXiv" : paper.file_name ? "PDF upload" : "");
  const citationLabel = paper.citation_count != null && `${paper.citation_count.toLocaleString()} citations`;
  const metadata = (compact ? [year, citationLabel, source] : [source, year]).filter(Boolean).join(" · ");

  return (
    <article className={`paper-card${compact ? " discovery-paper-card" : ""}`} data-checked={selection?.checked || undefined}>
      <div className="paper-card-heading">
        {selection && <input type="checkbox" aria-label={`Select ${title}`} checked={selection.checked}
          disabled={selection.disabled} onChange={selection.onChange} />}
        <div>
          <h3>{title}</h3>
          {!compact && authors.length > 0 && <p className="paper-card-authors">
            {expanded || authors.length <= 4 ? authors.join(", ") : `${authors.slice(0, 4).join(", ")} et al.`}
          </p>}
          {metadata && <p className="paper-card-venue" title={compact ? metadata : undefined}>{metadata}</p>}
          {compact && authors.length > 0 && <p className="paper-card-authors discovery-paper-authors">
            {expanded ? authors.join(", ") : authors[0]}
            {authors.length > 1 && <button type="button" className="discovery-text-action" aria-expanded={expanded}
              onClick={() => setExpanded(!expanded)}>{expanded ? "Show less" : `… +${authors.length - 1} more`}</button>}
          </p>}
        </div>
      </div>
      {!compact && summary && <div className="paper-card-summary">
        <p>{expanded || summary.length <= 175 ? summary : `${summary.slice(0, 175).trimEnd()}…`}</p>
        {summary.length > 175 && <button type="button" className="paper-more" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
          <Icon name="chevronDown" size={13} />{expanded ? "Show less" : "Show more"}
        </button>}
      </div>}
      <footer className="paper-card-footer">
        <div className="paper-card-facts">
          {!compact && "citation_count" in paper && <span title={paper.citation_source ? `Citation count from ${paper.citation_source}` : undefined}>
            <Icon name="message" size={13} />
            {paper.citation_count == null ? "Citation count unavailable" : `Cited by ${paper.citation_count.toLocaleString()}`}
          </span>}
          {status ? <span className="paper-card-status" data-status={paper.status}><i />{status}{progress}</span>
            : !importsEnabled && paper.importable ? <span>Imports disabled</span> : null}
          {paper.status === "failed" && onRetry && paper.import_id && importsEnabled &&
            <button className="paper-retry" type="button" disabled={busy} onClick={onRetry}>Retry import</button>}
        </div>
        <div className="paper-card-actions">
          {paper.from_library && <a href={`?view=library&paper=${encodeURIComponent(paper.document_id)}`}
            target="_blank" rel="noreferrer" aria-label={`Open ${title} in Library`} title="Open in Library"><Icon name="external" /></a>}
          {accessUrl && <a href={accessUrl} target="_blank" rel="noreferrer" className="paper-source-action"
            aria-label={`${accessLabel} for ${title}`}><Icon name={paper.pdf_url ? "file" : "external"} size={14} />{accessLabel}</a>}
          {(!paper.from_library || paper.doi) && sourceUrl && sourceUrl !== accessUrl && <a href={sourceUrl} target="_blank" rel="noreferrer"
            className="paper-source-action" aria-label={`View source for ${title}`} data-tooltip="View source">
            <span>{paper.doi ? "DOI" : "View source"}</span><Icon name="external" size={14} /></a>}
          {onBookmark && <button type="button" onClick={onBookmark} disabled={busy}
            aria-pressed={Boolean(paper.bookmark_id)} aria-label={`${bookmarkLabel}: ${title}`} data-tooltip={bookmarkLabel}>
            <Icon name={paper.bookmark_id ? "bookmarkFilled" : "bookmark"} />
          </button>}
          {onDismiss && <button type="button" onClick={onDismiss} disabled={busy}
            aria-label={`Remove ${title} from results`} data-tooltip="Remove from results"><Icon name="trash" /></button>}
        </div>
      </footer>
      {paper.status === "failed" && paper.message && <p className="paper-card-error">{paper.message}</p>}
    </article>
  );
}
