/** Review source metadata, explicitly approve imports, and select the Q&A scope. */
export default function PublicationPanel({ run, history, selectedIds, usingSelection, onUseSelection, onSelection, onApprove, onRetry, onOpen, importsEnabled, importLimit = 20, researchEnabled, busy }) {
  const selected = new Set(selectedIds ?? run.papers.filter((paper) => paper.selected).map((paper) => paper.id));
  const awaiting = run.status === "awaiting_selection";
  const importable = run.papers.filter((paper) => paper.importable !== false);

  function toggle(id) {
    const updated = new Set(selected);
    if (updated.has(id)) updated.delete(id); else updated.add(id);
    onSelection([...updated]);
  }

  return (
    <details open style={{ margin: "12px 24px", padding: "12px 16px", border: "1px solid var(--border)", borderRadius: 12, maxHeight: "44vh", overflowY: "auto", flexShrink: 0 }}>
      <summary><strong>Discovered papers · {run.status.replaceAll("_", " ")}</strong></summary>
      {history.length > 1 && <label>Discovery <select value={run.id} onChange={(event) => onOpen(event.target.value)}>{history.map((item) => <option value={item.id} key={item.id}>{item.question.slice(0, 90)}</option>)}</select></label>}
      <p>{run.message}</p>
      {run.filters && <p>{run.filters.date_basis === "first_submission" ? "First arXiv submission" : "Publication year (submission year for arXiv-only results)"}: {run.filters.start_year || "any year"}–{run.filters.end_year || "present"}</p>}
      {run.discovery_gaps?.length > 0 && <p>Search limits: {run.discovery_gaps.join("; ")}</p>}
      <label><input type="checkbox" checked={usingSelection} onChange={(event) => onUseSelection(event.target.checked)} /> Use this approved selection for questions</label>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: 12, marginTop: 12 }}>
        {run.papers.map((paper) => (
          <article key={paper.id} style={{ padding: 12, border: "1px solid var(--border)", borderRadius: 8 }}>
            <label style={{ display: "flex", gap: 8, alignItems: "start" }}><input type="checkbox" checked={selected.has(paper.id)} disabled={paper.importable === false || (!awaiting && !paper.selected) || busy} onChange={() => toggle(paper.id)} /><strong>{paper.title}</strong></label>
            <p>{[paper.authors.slice(0, 3).join(", ") + (paper.authors.length > 3 ? " et al." : ""), paper.year || paper.first_submitted?.slice(0, 10), paper.arxiv_id].filter(Boolean).join(" · ")}</p>
            <p>{paper.origins?.join(" · ")}{paper.citation_count != null && ` · ${paper.citation_count} citations`}</p>
            <p>{paper.abstract.slice(0, 320)}{paper.abstract.length > 320 ? "…" : ""}</p>
            <a href={paper.abstract_url} target="_blank" rel="noopener noreferrer">{paper.arxiv_id ? "View on arXiv" : "View on Semantic Scholar"}</a>
            {paper.importable === false && <p>No verified arXiv PDF. You can upload a copy in Paper Library.</p>}
            {paper.status === "ready" && Object.keys(paper.indexed_stats || {}).length > 0 && <section><h4>Indexed paper</h4><p>{Object.entries(paper.indexed_stats).filter(([key]) => key !== "summary").map(([key, value]) => `${value} ${key}`).join(" · ")}</p>{paper.indexed_stats.summary && <p>{paper.indexed_stats.summary}</p>}</section>}
            <p style={{ color: paper.status === "ready" ? "#22c55e" : ["failed", "deleted"].includes(paper.status) ? "#ef4444" : "#eab308" }}>{paper.status === "ready" ? "● Ready" : paper.status.replaceAll("_", " ")}{paper.progress > 0 ? ` · ${paper.progress}%` : ""}</p>
            {paper.selected && <p>{paper.message}</p>}
            {paper.status === "failed" && paper.import_id && importsEnabled && <button onClick={() => onRetry(paper.import_id)}>Retry approved import</button>}
          </article>
        ))}
      </div>
      {awaiting && <p>
        {importable.length <= importLimit && <button disabled={busy} onClick={() => onSelection(selected.size === importable.length ? [] : importable.map((p) => p.id))}>{selected.size === importable.length ? "Clear selection" : "Select all available PDFs"}</button>}
        <button disabled={selected.size === 0 || selected.size > importLimit || busy || !importsEnabled || !researchEnabled} onClick={() => onApprove([...selected])}>Approve download and ingestion ({selected.size})</button> Choose up to {importLimit} papers.
      </p>}
      {!awaiting && run.papers.some((paper) => paper.selected) && <p>Questions use the ready checked papers; pending and failed selections are reported as excluded. If none are ready, Research mode saves the question for explicit continuation.</p>}
    </details>
  );
}
