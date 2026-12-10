import { Fragment } from "react";
import metadataDot from "./assets/metadata-dot.svg";

const libraryDate = new Intl.DateTimeFormat(undefined, {
  month: "short", day: "numeric", hour: "numeric", minute: "2-digit",
});

export default function LibraryPaperText({ paper, title, heading = false }) {
  const Title = heading ? "h2" : "span";
  const Details = heading ? "div" : "span";
  const year = paper.year ?? paper.first_submitted?.slice(0, 4);
  const venue = paper.publisher || paper.venue || (paper.arxiv_id ? "arXiv" : null);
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
    <Details className="library-paper-details">
      <Title className="library-paper-title" title={title}>{title}</Title>
      {metadata.length > 0 && <span className="library-paper-metadata">
        {metadata.map((field, index) => <Fragment key={field.key}>
          {index > 0 && <img className="library-paper-dot" src={metadataDot} alt="" width={4} height={4} />}
          {field}
        </Fragment>)}
      </span>}
    </Details>
  );
}
