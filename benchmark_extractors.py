"""Compare PDF extractors without overwriting the working library.

Examples and measurement caveats are documented in docs/phase1-extraction.md.
Imports that load models are deferred so --help remains fast.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time
from uuid import uuid4


def build_parser() -> argparse.ArgumentParser:
    """Expose a small, explicit benchmark surface with opt-in indexing costs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True, help="The same PDFs for both extractors")
    parser.add_argument("--runs", type=int, default=2, choices=range(1, 4), help="First observed pass plus up to two repeats")
    parser.add_argument("--output", type=Path, default=Path("data/benchmarks"))
    parser.add_argument("--extractors", nargs="+", choices=("docling", "grobid"), default=["docling", "grobid"])
    parser.add_argument("--index", action="store_true", help="Also embed/index in newly named benchmark collections")
    parser.add_argument("--query", action="append", default=[], help="With --index, run the existing hybrid + Jina retrieval; repeatable")
    parser.add_argument("--disable-enrichment", action="store_true", help="Disable optional Docling image/formula/summary enrichment in this process")
    return parser


def _write_report(root: Path, report: dict) -> None:
    """Persist each result immediately and provide a short reviewable table."""
    (root / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# Extraction benchmark", "",
        "First observed/repeat passes are not guaranteed cold/warm starts. Inspect results.json for configuration and errors.", "",
        "| PDF | Extractor | Pass | Status | Extraction (s) | Total ready (s) | Chunks |",
        "|---|---|---|---|---|---|---|",
    ]
    if report.get("initialization_error"):
        lines[2:2] = [f"Initialization failed: {report['initialization_error']}", ""]
    for row in report["results"]:
        timings = row.get("timings", {})
        lines.append(f"| {row['file_name'].replace('|', ' ')} | {row['extractor']} | {row['pass']} | {row['status']} | {timings.get('extraction_seconds', '-')} | {row.get('ready_seconds', '-')} | {row.get('chunks', '-')} |")
    lines += ["", "Review headings/reading order, table values, equations, scanned-page coverage, retrieved evidence and source attribution before choosing a default. No automatic quality winner is assigned.", ""]
    (root / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    """Run comparable parses; indexing always uses new isolated collections."""
    from src.core.config import CONFIG

    if args.query and not args.index:
        raise ValueError("--query requires --index")
    for path in args.input:
        if not path.is_file() or path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected an existing PDF: {path}")
    if len(set(args.extractors)) != len(args.extractors):
        raise ValueError("Each extractor may be specified only once")
    if len({path.name for path in args.input}) != len(args.input):
        raise ValueError("Use distinct PDF filenames so per-paper retrieval scopes stay unambiguous")
    if args.disable_enrichment:
        for setting in ("ENABLE_IMAGE_DESCRIPTIONS", "ENABLE_PICTURE_CLASSIFICATION", "ENABLE_FORMULA_ENRICHMENT", "ENABLE_FORMULA_VALIDATION", "ENABLE_PAPER_SUMMARY"):
            setattr(CONFIG, setting, False)

    from src.indexing.chunking import ResearchPaperChunker
    from src.processing.extraction import extraction_profile, extract_pdf
    from src.utils import file_sha256

    if len({file_sha256(path) for path in args.input}) != len(args.input):
        raise ValueError("Benchmark input contains duplicate PDF content")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8]
    root = args.output / run_id
    root.mkdir(parents=True, exist_ok=False)
    report = {
        "run_id": run_id, "python": platform.python_version(), "platform": platform.platform(),
        "indexing_enabled": args.index, "enrichment_disabled": args.disable_enrichment,
        "profiles": {name: extraction_profile(name).settings for name in args.extractors},
        "method": "First observed and repeat passes in one process; no preprocessing cache reuse. Service/model boot and download state are not controlled. Original collection is never used.",
        "results": [],
    }
    _write_report(root, report)
    dense = sparse = None
    if args.index:
        from src.indexing.embedding import SparseEmbedding, build_dense_embedding
        started = time.perf_counter()
        try:
            dense, sparse = build_dense_embedding(), SparseEmbedding()
        except Exception as exc:
            report["initialization_error"] = f"{type(exc).__name__}: {exc}"
            _write_report(root, report)
            raise
        report["embedding_initialization_seconds"] = time.perf_counter() - started

    try:
        for name in args.extractors:
            for repeat in range(1, args.runs + 1):
                index = None
                try:
                    if args.index:
                        from src.retrieval.vectordb import QdrantVDB
                        index = QdrantVDB(
                            collection_name=f"openpaper-benchmark-{run_id}-{name}-{repeat}",
                            vector_dim=CONFIG.EMBEDDING_DIMENSION, url=CONFIG.QDRANT_URL,
                            api_key=CONFIG.QDRANT_API_KEY,
                        )
                        # Never reuse even a benchmark-named existing collection.
                        if index.client.collection_exists(index.collection_name):
                            raise RuntimeError("Benchmark collection already exists; refusing reuse")
                        index.create_collection()
                    for pdf in args.input:
                        row = {"file_name": pdf.name, "extractor": name, "pass": repeat}
                        started = time.perf_counter()
                        try:
                            if args.index:
                                from src.indexing.ingestion import ingest_pdf_to_qdrant
                                result = ingest_pdf_to_qdrant(
                                    pdf, extractor=name, processed_root=root / "artifacts" / f"pass-{repeat}",
                                    dense_embed=dense, sparse_embed=sparse, vectordb=index,
                                ).to_dict()
                                row.update(result)
                                row["ready_seconds"] = time.perf_counter() - started
                                row["collection"] = index.collection_name
                                if args.query:
                                    from src.retrieval.retriever import Retriever
                                    retrieval = Retriever(index, dense, sparse)
                                    row["retrieval"] = []
                                    for query in args.query:
                                        points, latency = retrieval.search(query, paper_filter=pdf.name, top_k=10, use_hybrid_search=True, reranking=bool(CONFIG.JINA_API))
                                        row["retrieval"].append({
                                            "query": query, "seconds": latency,
                                            "rerank_applied": bool(points) and all("jina_score" in p.payload for p in points),
                                            "sources": [p.payload for p in points],
                                        })
                            else:
                                processed = extract_pdf(pdf, root / "artifacts" / f"pass-{repeat}", extraction_profile(name))
                                extraction_seconds = time.perf_counter() - started
                                chunk_started = time.perf_counter()
                                chunks = ResearchPaperChunker().create_chunks(processed.document, processed.document_id, pdf.name)
                                if not chunks:
                                    raise ValueError("Parser produced no searchable chunks")
                                row.update(
                                    status="parsed_and_chunked", chunks=len(chunks), stats=processed.stats,
                                    document_id=processed.document_id,
                                    artifact_dir=str(processed.output_dir),
                                    extraction_profile=extraction_profile(name).fingerprint,
                                    timings={"extraction_seconds": extraction_seconds, "chunking_seconds": time.perf_counter() - chunk_started},
                                )
                        except Exception as exc:
                            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                        row["observed_seconds"] = time.perf_counter() - started
                        report["results"].append(row)
                        _write_report(root, report)
                        print(f"{name} pass {repeat}: {pdf.name}: {row['status']} ({row['observed_seconds']:.2f}s)", flush=True)
                finally:
                    if index is not None:
                        index.client.close()
    finally:
        _write_report(root, report)
    print(f"Report: {root / 'report.md'}", flush=True)
    return int(any(row["status"] == "failed" for row in report["results"]))


def main() -> int:
    """Validate CLI input and return a nonzero exit code for benchmark failures."""
    parser = build_parser()
    args = parser.parse_args()
    try:
        return run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
