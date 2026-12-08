"""End-to-end ingestion for PDFs and legacy Markdown collections."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import logging
from pathlib import Path
import time
from typing import Callable

from src.core.config import CONFIG
from src.core.database import index_lock
from src.indexing.chunking import MarkdownChunking, ResearchPaperChunker
from src.indexing.embedding import DenseEmbedder, SparseEmbedding, build_dense_embedding
from src.processing.extraction import extract_pdf, extraction_profile, ingestion_profile, load_extracted_pdf
from src.utils import file_sha256
from src.retrieval.vectordb import QdrantVDB, UploadError

logger = logging.getLogger("__main__" if __name__ == "__main__" else "src.ingestion")

ProgressCallback = Callable[[str, int, str], None]


@dataclass(slots=True)
class IngestionResult:
    """Describe verified index output, parser provenance, artifacts and timings."""

    document_id: str
    file_name: str
    chunks: int
    pages: int
    tables: int
    figures: int
    processing_seconds: float
    vision_enriched: bool
    formulas: int = 0
    summary_generated: bool = False
    used_cached_preprocessing: bool = False
    artifacts: dict[str, str] = field(default_factory=dict)
    status: str = "indexed"
    extractor: str = "docling"
    extraction_profile: str = ""
    ingestion_profile: str = ""
    extraction_warnings: list[str] = field(default_factory=list)
    extraction_limitations: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    source_sha256: str = ""

    def to_dict(self) -> dict:
        """Return a JSON-compatible record for API jobs and CLI manifests."""
        return asdict(self)


def _progress(callback: ProgressCallback | None, stage: str, percent: int, message: str):
    """Publish one stage consistently to logs and the caller's status store."""
    logger.info("%s (%d%%): %s", stage, percent, message)
    if callback:
        callback(stage, percent, message)


def build_dependencies() -> tuple[DenseEmbedder, SparseEmbedding, QdrantVDB]:
    """Build the existing embedding/index services without changing retrieval."""
    dense = build_dense_embedding()
    sparse = SparseEmbedding()
    vectordb = QdrantVDB(
        collection_name=CONFIG.QDRANT_COLLECTION,
        vector_dim=CONFIG.EMBEDDING_DIMENSION,
        url=CONFIG.QDRANT_URL,
        api_key=CONFIG.QDRANT_API_KEY,
    )
    vectordb.create_collection()
    return dense, sparse, vectordb


def _embed_and_upload(
    chunks,
    *,
    document_id: str,
    dense_embed: DenseEmbedder,
    sparse_embed: SparseEmbedding,
    vectordb: QdrantVDB,
    progress_callback: ProgressCallback | None,
    timings: dict[str, float] | None = None,
):
    """Embed shared chunks, replace the document, and verify its indexed count."""
    if not chunks:
        raise ValueError("Document parsing produced no searchable chunks")

    texts = [chunk.page_content for chunk in chunks]
    _progress(progress_callback, "embedding", 65, f"Embedding {len(texts)} chunks")
    started = time.perf_counter()
    dense_vectors = dense_embed.embed_batch(texts)
    sparse_vectors = sparse_embed.embed_batch(texts)
    if timings is not None:
        timings["embedding_seconds"] = time.perf_counter() - started

    embedded_documents = []
    for chunk, dense_vector, sparse_vector in zip(
        chunks, dense_vectors, sparse_vectors, strict=True
    ):
        payload = {
            **chunk.metadata,
            "text": chunk.page_content,
        }
        embedded_documents.append({
            "id": chunk.metadata["id"],
            "dense_vector": dense_vector,
            "sparse_vector": sparse_vector,
            "payload": payload,
        })

    _progress(progress_callback, "indexing", 90, "Uploading vectors to Qdrant")
    started = time.perf_counter()
    with index_lock(vectordb):
        # Use the raw client here: the outer lock covers the entire replacement,
        # and acquiring a second exclusive session lock would deadlock itself.
        from qdrant_client import models
        vectordb.client.delete(
            collection_name=vectordb.collection_name,
            points_selector=models.Filter(must=[models.FieldCondition(
                key="document_id", match=models.MatchValue(value=document_id),
            )]), wait=True,
        )
        vectordb.upload(embedded_documents)
        indexed_count = vectordb.document_chunk_count(document_id)
    if indexed_count != len(embedded_documents):
        raise UploadError(
            f"Qdrant verification found {indexed_count} chunks; "
            f"expected {len(embedded_documents)}"
        )
    if timings is not None:
        timings["indexing_seconds"] = time.perf_counter() - started


def ingest_pdf_to_qdrant(
    pdf_path: Path,
    *,
    file_name: str | None = None,
    dense_embed: DenseEmbedder | None = None,
    sparse_embed: SparseEmbedding | None = None,
    vectordb: QdrantVDB | None = None,
    progress_callback: ProgressCallback | None = None,
    force: bool = False,
    reuse_processed: bool = False,
    extractor: str | None = None,
    processed_root: Path | None = None,
    index_document_id: str | None = None,
    owner_id: str | None = None,
) -> IngestionResult:
    """Index a PDF using the selected extractor and the existing chunker.

    A matching, complete ingestion profile can be skipped. A different/legacy
    profile requires explicit force or a separate collection, protecting the
    working corpus from accidental extractor changes. Artifact reuse is also
    profile-scoped and never bypasses extraction configuration checks.
    """
    started = time.perf_counter()
    pdf_path = Path(pdf_path)
    display_name = file_name or pdf_path.name
    source_hash = file_sha256(pdf_path)
    document_id = index_document_id or source_hash
    profile = extraction_profile(extractor)
    index_profile = ingestion_profile(profile)
    artifact_root = Path(processed_root or CONFIG.PROCESSED_DIR)
    timings: dict[str, float] = {}

    if dense_embed is None or sparse_embed is None or vectordb is None:
        dense_embed, sparse_embed, vectordb = build_dependencies()

    existing = vectordb.document_index_status(document_id, index_profile) if not force else None
    if existing and not existing["complete"]:
        raise ValueError(
            "This PDF has a different, legacy, or incomplete ingestion profile in "
            "this collection. Use force=True/CLI --force for an intentional rebuild, "
            "or a separate benchmark collection; existing points were not changed."
        )
    if existing:
        _progress(progress_callback, "complete", 100, "This PDF is already indexed")
        return IngestionResult(
            document_id=document_id,
            file_name=display_name,
            chunks=existing["indexed_chunks"],
            pages=0,
            tables=0,
            figures=0,
            processing_seconds=time.perf_counter() - started,
            vision_enriched=False,
            status="already_indexed",
            extractor=profile.extractor,
            extraction_profile=profile.fingerprint,
            ingestion_profile=index_profile,
            source_sha256=source_hash,
        )

    processed = (
        load_extracted_pdf(pdf_path, artifact_root, profile)
        if reuse_processed
        else None
    )
    used_cached_preprocessing = processed is not None
    if processed is None:
        _progress(
            progress_callback,
            "parsing",
            10,
            f"Extracting PDF with {profile.extractor}",
        )
        extraction_started = time.perf_counter()
        processed = extract_pdf(pdf_path, artifact_root, profile)
        timings["extraction_seconds"] = time.perf_counter() - extraction_started
    else:
        _progress(
            progress_callback,
            "parsing",
            40,
            "Reusing completed preprocessing artifacts",
        )
        timings["extraction_seconds"] = 0.0

    _progress(progress_callback, "chunking", 50, "Creating structure-aware chunks")
    chunking_started = time.perf_counter()
    chunker = ResearchPaperChunker()
    chunks = chunker.create_chunks(
        processed.document,
        document_id=document_id,
        file_name=display_name,
    )
    timings["chunking_seconds"] = time.perf_counter() - chunking_started
    for chunk in chunks:
        chunk.metadata.update(
            extractor=profile.extractor,
            extraction_profile=profile.fingerprint,
            ingestion_profile=index_profile,
            source_sha256=source_hash,
            **({"owner_id": owner_id} if owner_id else {}),
        )
    _embed_and_upload(
        chunks,
        document_id=document_id,
        dense_embed=dense_embed,
        sparse_embed=sparse_embed,
        vectordb=vectordb,
        progress_callback=progress_callback,
        timings=timings,
    )

    result = IngestionResult(
        document_id=document_id,
        file_name=display_name,
        chunks=len(chunks),
        pages=processed.stats["pages"],
        tables=processed.stats["tables"],
        figures=processed.stats["figures"],
        processing_seconds=time.perf_counter() - started,
        vision_enriched=processed.vision_enriched,
        formulas=processed.stats.get("formulas", 0),
        summary_generated=bool(processed.stats.get("summary_generated", False)),
        used_cached_preprocessing=used_cached_preprocessing,
        extractor=profile.extractor,
        extraction_profile=profile.fingerprint,
        ingestion_profile=index_profile,
        extraction_warnings=processed.stats.get("extraction_warnings", []),
        extraction_limitations=processed.stats.get("limitations", []),
        timings=timings,
        artifacts={
            "output_dir": str(processed.output_dir),
            "markdown": str(processed.markdown_path),
            "json": str(processed.json_path),
            "processing_metadata": str(processed.output_dir / "processing.json"),
            **({"tei": str(processed.output_dir / "document.tei.xml")} if profile.extractor == "grobid" else {}),
            **(
                {"summary": str(processed.summary_path)}
                if processed.summary_path is not None
                else {}
            ),
        },
        source_sha256=source_hash,
    )
    _progress(progress_callback, "complete", 100, f"Indexed {len(chunks)} chunks")
    return result


def ingest_markdown_to_qdrant(
    input_path: Path,
    *,
    dense_embed: DenseEmbedder | None = None,
    sparse_embed: SparseEmbedding | None = None,
    vectordb: QdrantVDB | None = None,
) -> list[IngestionResult]:
    """Retain support for existing Markdown corpora using safer legacy chunks."""
    input_path = Path(input_path)
    md_files = sorted(input_path.glob("*.md")) if input_path.exists() else []
    if not md_files:
        raise ValueError(f"No Markdown files available: {input_path}")

    if dense_embed is None or sparse_embed is None or vectordb is None:
        dense_embed, sparse_embed, vectordb = build_dependencies()
    chunker = MarkdownChunking()
    results: list[IngestionResult] = []

    for md_file in md_files:
        started = time.perf_counter()
        markdown_text = md_file.read_text(encoding="utf-8")
        document_id = sha256(markdown_text.encode("utf-8")).hexdigest()
        if vectordb.document_exists(document_id):
            logger.info("Skipping already indexed file %s", md_file.name)
            continue
        chunks = chunker.create_chunks(markdown_text, document_id, md_file.name)
        _embed_and_upload(
            chunks,
            document_id=document_id,
            dense_embed=dense_embed,
            sparse_embed=sparse_embed,
            vectordb=vectordb,
            progress_callback=None,
        )
        results.append(IngestionResult(
            document_id=document_id,
            file_name=md_file.name,
            chunks=len(chunks),
            pages=0,
            tables=0,
            figures=0,
            processing_seconds=time.perf_counter() - started,
            vision_enriched=False,
            extractor="markdown",
        ))
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ingest_markdown_to_qdrant(Path("md-research-papers-final"))
