"""Select a PDF parser and isolate artifacts by reproducible extraction profile.

The Docling parser and chunker retain their existing behavior. Grobid adapts its
TEI output to the same document type, so downstream embedding/search is shared.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
from typing import TYPE_CHECKING

from src.core.config import CONFIG
from src.utils import write_json_atomically as _write_json_atomically

if TYPE_CHECKING:
    from src.processing.preprocessing import ProcessedDocument


def _fingerprint(values: dict) -> str:
    """Hash configuration deterministically without including provider secrets."""
    return sha256(json.dumps(values, sort_keys=True).encode("utf-8")).hexdigest()


def _version(package: str) -> str:
    """Include installed parser/schema versions in cache compatibility checks."""
    try:
        return version(package)
    except PackageNotFoundError:
        return "unavailable"


@dataclass(frozen=True, slots=True)
class ExtractionProfile:
    """Identify output-affecting parser settings and their artifact namespace."""

    extractor: str
    settings: dict
    fingerprint: str

    def artifact_root(self, root: Path) -> Path:
        """Keep each extractor/profile separate beneath the caller's output root."""
        return Path(root) / f"{self.extractor}-{self.fingerprint[:16]}"


def extraction_profile(extractor: str | None = None) -> ExtractionProfile:
    """Resolve a parser profile; reject unknown names instead of falling back."""
    name = extractor or CONFIG.PDF_EXTRACTOR
    if name not in {"docling", "grobid"}:
        raise ValueError("PDF extractor must be 'docling' or 'grobid'")
    settings = {"adapter_version": 1, "extractor": name, "docling_core": _version("docling-core")}
    if name == "docling":
        keys = (
            "OCR_MODE", "DOCLING_DEVICE", "DOCLING_NUM_THREADS",
            "ENABLE_IMAGE_DESCRIPTIONS", "ENABLE_PICTURE_CLASSIFICATION",
            "ENABLE_FORMULA_ENRICHMENT", "ENABLE_FORMULA_VALIDATION",
            "FORMULA_VALIDATION_MAX", "ENABLE_PAPER_SUMMARY",
            "PAPER_SUMMARY_MAX_INPUT_CHARS", "GEMINI_VISION_MODEL",
            "GEMINI_VISION_FALLBACK_MODEL",
        )
        settings.update({key: getattr(CONFIG, key) for key in keys})
        settings.update(docling=_version("docling"), enrichment_key_present=bool(CONFIG.GEMINI_API_KEY))
    else:
        settings.update(model_version=CONFIG.GROBID_MODEL_VERSION, consolidation=False, coordinates=True)
    return ExtractionProfile(name, settings, _fingerprint(settings))


def ingestion_profile(profile: ExtractionProfile) -> str:
    """Identify chunk/embedding compatibility independently of parser artifacts."""
    cloudflare = CONFIG.EMBEDDING_PROVIDER.lower() in {"cloudflare", "workers-ai", "workers_ai"}
    return _fingerprint({
        "schema_version": 1,
        "extraction_profile": profile.fingerprint,
        "chunk_max_tokens": CONFIG.CHUNK_MAX_TOKENS,
        "chunk_tokenizer": CONFIG.EMBEDDING_MODEL,
        "chunker_version": _version("docling"),
        "embedding_provider": CONFIG.EMBEDDING_PROVIDER,
        "embedding_model": CONFIG.CLOUDFLARE_EMBEDDING_MODEL if cloudflare else CONFIG.EMBEDDING_MODEL,
        "embedding_dimension": CONFIG.EMBEDDING_DIMENSION,
        "sparse_model": "Qdrant/bm42-all-minilm-l6-v2-attentions",
    })


def load_extracted_pdf(pdf_path: Path, root: Path, profile: ExtractionProfile) -> ProcessedDocument | None:
    """Reuse only complete artifacts whose recorded profile matches this request."""
    from src.processing.preprocessing import load_processed_pdf, processed_output_directory

    profile_root = profile.artifact_root(root)
    metadata_path = processed_output_directory(pdf_path, profile_root) / "processing.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("extraction_profile") != profile.fingerprint:
            return None
    except (OSError, ValueError, TypeError):
        return None
    return load_processed_pdf(pdf_path, profile_root)


def extract_pdf(pdf_path: Path, root: Path, profile: ExtractionProfile) -> ProcessedDocument:
    """Run the selected parser and atomically stamp its completed artifacts."""
    if profile.extractor == "docling":
        from src.processing.preprocessing import process_pdf
    else:
        from src.processing.grobid import process_pdf

    processed = process_pdf(pdf_path, profile.artifact_root(root))
    marker = processed.output_dir / "processing.json"
    metadata = json.loads(marker.read_text(encoding="utf-8"))
    metadata.update(
        extractor=profile.extractor,
        extraction_profile=profile.fingerprint,
        extraction_settings=profile.settings,
    )
    _write_json_atomically(marker, metadata, ensure_ascii=False)
    return processed
