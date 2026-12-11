import { useState } from "react";
import useApi from "./useApi";

export function paperTitle(paper) {
  const name = paper.title || paper.file_name || paper.arxiv_id || "Untitled paper";
  const title = name.replace(/\.pdf$/i, "") || name;
  const arxivId = paper.arxiv_id;
  return arxivId && (title === arxivId || title === arxivId.replace("/", "_")) ? `arXiv:${arxivId}` : title;
}

export function paperMatchesQuery(paper, search) {
  return [paperTitle(paper), paper.file_name, paper.arxiv_id, ...(paper.authors ?? [])]
    .some((value) => value?.toLowerCase().includes(search));
}

export function paperSource(paper) {
  return paper.doi ? `https://doi.org/${encodeURIComponent(paper.doi).replaceAll("%2F", "/")}` : paper.abstract_url;
}

export function citationTitle(source) {
  return (source.paper_title || source.paper)?.replace(/\.pdf$/i, "").trim() || "Paper passage";
}

export function citationPaperUrl(source) {
  return typeof source.document_id === "string" && /^[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(source.document_id)
    ? `?view=library&paper=${encodeURIComponent(source.document_id)}` : undefined;
}

export function usePaperActions(paper, onFeedback) {
  const api = useApi();
  const [openingPdf, setOpeningPdf] = useState(false);

  async function copy(text, label) {
    try {
      await navigator.clipboard.writeText(text);
      onFeedback(`${label} copied.`);
    } catch {
      onFeedback(`Could not copy ${label.toLowerCase()}.`, true);
    }
  }

  function copyCitation() {
    const authors = paper.authors?.join(", ");
    const year = paper.year || paper.first_submitted?.slice(0, 4) || "n.d.";
    const title = paperTitle(paper);
    const citationTitle = /[.!?]$/.test(title) ? title : `${title}.`;
    const citation = [authors && `${authors}.`, `(${year}).`, citationTitle,
      paper.venue || (paper.arxiv_id ? "arXiv" : null), paperSource(paper)].filter(Boolean).join(" ");
    return copy(citation, "Citation");
  }

  async function viewUploadedPdf() {
    const tab = window.open("about:blank", "_blank");
    if (!tab) { onFeedback("Allow pop-ups to open the PDF.", true); return; }
    tab.opener = null;
    setOpeningPdf(true);
    try {
      const pdf = await api(`/documents/${paper.document_id}/pdf`, { headers: { Accept: "application/pdf" } });
      if (tab.closed) return;
      const url = URL.createObjectURL(pdf);
      window.setTimeout(() => URL.revokeObjectURL(url), 60000);
      tab.location.replace(url);
    } catch (failure) {
      tab.close();
      onFeedback(failure.message, true);
    } finally {
      setOpeningPdf(false);
    }
  }

  return { copy, copyCitation, viewUploadedPdf, openingPdf };
}
