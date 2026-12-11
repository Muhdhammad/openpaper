export const pendingPaperStatuses = new Set(["queued", "acquiring", "ingesting", "processing", "retrying"]);

export function isReadyPaper(paper) {
  return paper.status === "ready" && Boolean(paper.document_id);
}
