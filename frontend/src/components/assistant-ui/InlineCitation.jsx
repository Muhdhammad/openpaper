// Adapted from https://r.assistant-ui.com/elements-inline-citation.json (MIT, see LICENSE).
import { PreviewCard } from "@base-ui/react/preview-card";

export function Citation({ index, source }) {
  const number = index + 1;
  return (
    <PreviewCard.Root>
      <PreviewCard.Trigger className="inline-citation-trigger" delay={0} render={<button type="button" />}
        aria-label={`Source ${number}: ${source.title}`}>
        {number}
      </PreviewCard.Trigger>
      <PreviewCard.Portal>
        <PreviewCard.Positioner className="inline-citation-positioner" side="top" sideOffset={8}>
          <PreviewCard.Popup className="inline-citation-popup">
            <p className="inline-citation-title">{source.title}</p>
            {source.location && <p className="inline-citation-location">{source.location}</p>}
            {source.snippet && <p className="inline-citation-snippet">{source.snippet}</p>}
            {source.url && <a href={source.url} target="_blank" rel="noopener noreferrer">Open paper</a>}
          </PreviewCard.Popup>
        </PreviewCard.Positioner>
      </PreviewCard.Portal>
    </PreviewCard.Root>
  );
}

export function PaperCitation({ source }) {
  const title = source.paper?.replace(/\.pdf$/i, "") || "Paper passage";
  const pages = source.page_start != null
    ? source.page_end > source.page_start ? `pp. ${source.page_start}–${source.page_end}` : `p. ${source.page_start}`
    : source.chunk_index != null ? `Chunk ${source.chunk_index}` : "";
  const section = Array.isArray(source.section) ? source.section.join(" › ") : source.section;
  const url = typeof source.document_id === "string" && /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(source.document_id)
    ? `?view=library&paper=${encodeURIComponent(source.document_id)}` : undefined;
  return <Citation index={source.citation_id - 1} source={{ title, location: [pages, section].filter(Boolean).join(" · "), snippet: source.snippet, url }} />;
}
