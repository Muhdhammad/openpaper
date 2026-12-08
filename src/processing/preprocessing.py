"""Adaptive PDF parsing for the OpenPaper ingestion pipeline.

Docling remains the source of truth for layout, reading order and provenance.
OCR is automatic and only applied to bitmap regions that need it. Vision
descriptions are optional enrichment: a quota or network failure never makes
the core text/table ingestion unavailable.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
import shutil
import time
import unicodedata
import warnings

# Docling's optional CPU classifier may invoke torch.compile, which expects the
# Visual C++ compiler on Windows. Eager execution is portable and sufficient for
# an ingestion worker. These flags must be set before importing Docling/PyTorch.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if os.name == "nt":
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import pypdfium2 as pdfium
import requests

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    OcrAutoOptions,
    PdfPipelineOptions,
    PictureDescriptionApiOptions,
    TableFormerMode,
    TableStructureOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import (
    DocItemLabel,
    DoclingDocument,
    ImageRefMode,
    PictureItem,
    RefItem,
    TextItem,
    TitleItem,
)
from docling_core.types.doc.labels import PictureClassificationLabel

from src.core.config import CONFIG
from src.utils import file_sha256 as _file_sha256
from src.utils import write_json_atomically as _write_json_atomically

warnings.filterwarnings("ignore", message=".*pin_memory.*")

logger = logging.getLogger("__main__" if __name__ == "__main__" else "src.preprocessing")
_selected_gemini_model: str | None = None
_gemini_model_checked = False

FIGURE_PROMPT = """Describe this research-paper figure in 120-180 words for
semantic search. State its scientific purpose, figure type, important
components, arrows or relationships, axes, legends, technical labels, and
visible numerical trends. Preserve visible labels and numbers exactly. Describe
only what the image supports, identify uncertainty instead of guessing, and
omit introductory filler such as "Based on the provided figure." Return one
concise paragraph and end with a complete sentence."""

FIGURE_RETRY_PROMPT = """Rewrite the description of this research-paper figure
as one complete paragraph of no more than 120 words. Prioritize its scientific
purpose, components, relationships, axes, legends, labels, and important
numerical trends. Use only visible evidence, omit introductory filler, and end
with a complete sentence."""

PAPER_SUMMARY_PROMPT = """Create a faithful 180-250 word research-paper summary
using only the supplied extracted evidence. Cover the problem, core method,
data or evaluation setting, main reported results, and stated limitations or
future work when available. Preserve exact headline metrics from the supplied
tables when they are available; do not invent missing numbers or claims. Use
concise Markdown with the headings: Overview, Method, Results, and Limitations.
This is an AI-generated navigation aid, not source evidence.

EXTRACTED PAPER EVIDENCE:
"""

FORMULA_VALIDATION_PROMPT = """You are checking one equation cropped directly
from a research paper. Compare the crop with the current OCR LaTeX and correct
only visible recognition mistakes such as accents, vector notation, operators,
subscripts, superscripts, brackets, and concatenation symbols. Preserve the
mathematics and return only LaTeX, without dollar signs, code fences, an
equation number, or an explanation.

CURRENT LATEX:
"""

_TEXT_REPLACEMENTS = {
    "state-of-theart": "state-of-the-art",
    "proteinprotein": "protein-protein",
    "nodeneighbor": "node-neighbor",
    "weonly": "we only",
    "filterbased": "filter-based",
    "fullysupervised": "fully supervised",
    "Wewere": "We were",
    "Weextensively": "We extensively",
    "Westart": "We start",
    "SAMacross": "SAM across",
    "pixelprecise": "pixel-precise",
}

_ACCENT_MARKS = {
    "ˇ": "\N{COMBINING CARON}",
    "´": "\N{COMBINING ACUTE ACCENT}",
    "`": "\N{COMBINING GRAVE ACCENT}",
    "¨": "\N{COMBINING DIAERESIS}",
    "˙": "\N{COMBINING DOT ABOVE}",
}


@dataclass(slots=True)
class ProcessedDocument:
    """Shared parsed-document contract consumed by structural chunking.

    Docling and the Grobid adapter both provide this shape. The document retains
    only available source provenance; processing metadata records limitations.
    """
    document_id: str
    source_path: Path
    output_dir: Path
    markdown_path: Path
    json_path: Path
    summary_path: Path | None
    document: DoclingDocument
    stats: dict
    processing_seconds: float
    vision_enriched: bool


def processed_output_directory(
    pdf_path: Path,
    output_root: Path | None = None,
    *,
    document_id: str | None = None,
) -> Path:
    """Return the stable artifact directory for a PDF's content."""
    pdf_path = Path(pdf_path)
    document_id = document_id or _file_sha256(pdf_path)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "-", pdf_path.stem).strip("-_") or "paper"
    return Path(output_root or CONFIG.PROCESSED_DIR) / f"{safe_stem}-{document_id[:12]}"


def load_processed_pdf(
    pdf_path: Path,
    output_root: Path | None = None,
) -> ProcessedDocument | None:
    """Load a completed preprocessing result so later-stage retries are cheap."""
    pdf_path = Path(pdf_path)
    document_id = _file_sha256(pdf_path)
    output_dir = processed_output_directory(
        pdf_path,
        output_root,
        document_id=document_id,
    )
    markdown_path = output_dir / "document.md"
    json_path = output_dir / "document.json"
    metadata_path = output_dir / "processing.json"
    if not (markdown_path.is_file() and json_path.is_file() and metadata_path.is_file()):
        return None

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("document_id") != document_id or not metadata.get("complete"):
            return None
        document = DoclingDocument.load_from_json(json_path)
        summary_candidate = output_dir / "summary.md"
        return ProcessedDocument(
            document_id=document_id,
            source_path=pdf_path,
            output_dir=output_dir,
            markdown_path=markdown_path,
            json_path=json_path,
            summary_path=summary_candidate if summary_candidate.is_file() else None,
            document=document,
            stats=metadata.get("stats") or _document_stats(document),
            processing_seconds=float(metadata.get("processing_seconds", 0.0)),
            vision_enriched=bool(metadata.get("vision_enriched", False)),
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring invalid cached preprocessing for %s: %s", pdf_path.name, exc)
        return None


def _repair_misplaced_accent(match: re.Match) -> str:
    mark, letter = match.groups()
    return unicodedata.normalize("NFC", letter + _ACCENT_MARKS[mark])


def clean_extracted_text(text: str) -> str:
    """Repair high-confidence PDF extraction artifacts without rewriting prose."""
    cleaned = re.sub(r"([ˇ´`¨˙])\s*([A-Za-z])", _repair_misplaced_accent, text)
    for source, replacement in _TEXT_REPLACEMENTS.items():
        cleaned = cleaned.replace(source, replacement)
    cleaned = re.sub(r"glyph\[vector\]\s*([A-Za-z])", r"vector \1", cleaned)
    cleaned = re.sub(r"(?<=\d)\s*\.\s*(?=\d)", ".", cleaned)
    cleaned = re.sub(r"&(?=[A-Za-z])", "& ", cleaned)
    cleaned = re.sub(r"\b([A-Za-z])\s+-\s*th\b", r"\1-th", cleaned)
    cleaned = re.sub(
        r"\s*-(?=(?:we|but|however|instead|thus|this|these|including|in concordance)\b)",
        "—",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([([])\s+", r"\1", cleaned)
    cleaned = re.sub(r"\s+([)\]])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def _normalize_title_block(document: DoclingDocument) -> int:
    """Demote author names and restore first-page title-block reading order."""
    abstract = next(
        (
            item
            for item in document.texts
            if item.label == DocItemLabel.SECTION_HEADER
            and item.text.strip().casefold() == "abstract"
            and item.prov
        ),
        None,
    )
    if abstract is None:
        return 0

    abstract_prov = abstract.prov[0]
    candidates = []
    author_footnote = re.compile(
        r"(?:[∗*†‡]|corresponding author|equal contribution|work performed)",
        re.IGNORECASE,
    )
    for item in document.texts:
        if not item.prov or item.prov[0].page_no != abstract_prov.page_no:
            continue
        normal_title_item = item.label in {
            DocItemLabel.TITLE,
            DocItemLabel.SECTION_HEADER,
            DocItemLabel.TEXT,
        }
        author_note = (
            item.label == DocItemLabel.FOOTNOTE and author_footnote.search(item.text)
        )
        if not normal_title_item and not author_note:
            continue
        if author_note or item.prov[0].bbox.b >= abstract_prov.bbox.t:
            candidates.append(item)

    header_candidates = [
        item
        for item in candidates
        if item.label in {DocItemLabel.TITLE, DocItemLabel.SECTION_HEADER}
    ]
    if not header_candidates:
        return 0

    title = max(header_candidates, key=lambda item: item.prov[0].bbox.t)
    changed = 0
    for item in header_candidates:
        expected = DocItemLabel.TITLE if item is title else DocItemLabel.TEXT
        if item.label != expected:
            item_data = item.model_dump()
            item_data.pop("level", None)
            item_data["label"] = expected
            item_index = int(item.self_ref.rsplit("/", 1)[-1])
            item_type = TitleItem if expected == DocItemLabel.TITLE else TextItem
            document.texts[item_index] = item_type.model_validate(item_data)
            changed += 1

    candidate_refs = {item.self_ref for item in candidates}
    sorted_refs = [
        item.self_ref
        for item in sorted(
            candidates,
            key=lambda item: (
                -round(item.prov[0].bbox.t / 10),
                item.prov[0].bbox.l,
            ),
        )
    ]
    remaining = [
        child for child in document.body.children if child.cref not in candidate_refs
    ]
    abstract_index = next(
        (i for i, child in enumerate(remaining) if child.cref == abstract.self_ref),
        0,
    )
    ref_lookup = {child.cref: child for child in document.body.children}
    reordered = [ref_lookup[ref] for ref in sorted_refs]
    document.body.children = (
        remaining[:abstract_index] + reordered + remaining[abstract_index:]
    )
    return changed


def _repair_table_caption_links(document: DoclingDocument) -> int:
    """Associate numbered table captions with tables in document order."""
    numbered_captions: dict[int, TextItem] = {}
    for item in document.texts:
        if item.label != DocItemLabel.CAPTION:
            continue
        match = re.match(r"Table\s+(\d+)\s*:", item.text, re.IGNORECASE)
        if match:
            numbered_captions[int(match.group(1))] = item
    if not numbered_captions or not document.tables:
        return 0

    ordered_tables = sorted(
        document.tables,
        key=lambda table: (
            table.prov[0].page_no if table.prov else 10**9,
            -(table.prov[0].bbox.t if table.prov else 0),
        ),
    )
    numbered_refs = {caption.self_ref for caption in numbered_captions.values()}
    for table in document.tables:
        table.captions = [ref for ref in table.captions if ref.cref not in numbered_refs]
        table.children = [ref for ref in table.children if ref.cref not in numbered_refs]

    changed = 0
    for number, caption in numbered_captions.items():
        if number > len(ordered_tables):
            continue
        table = ordered_tables[number - 1]
        caption.parent = RefItem(cref=table.self_ref)
        table.captions.append(RefItem(cref=caption.self_ref))
        table.children.insert(0, RefItem(cref=caption.self_ref))
        changed += 1

    document.body.children = [
        child for child in document.body.children if child.cref not in numbered_refs
    ]

    # Column-group labels are redundant once each caption is attached to its table.
    children = document.body.children
    index = 0
    while index + 1 < len(children):
        item = children[index].resolve(document)
        next_item = children[index + 1].resolve(document)
        if (
            isinstance(item, TextItem)
            and item.text.strip().casefold() in {"transductive", "inductive"}
            and next_item in ordered_tables
        ):
            item.text = ""
            item.orig = ""
            changed += 1
        index += 1
    return changed


def _merge_cross_page_paragraphs(document: DoclingDocument) -> int:
    """Join paragraphs split by page furniture, footnotes, figures, or tables."""
    children = document.body.children
    skippable_labels = {
        DocItemLabel.PAGE_HEADER,
        DocItemLabel.PAGE_FOOTER,
        DocItemLabel.FOOTNOTE,
        DocItemLabel.CAPTION,
        DocItemLabel.TABLE,
        DocItemLabel.PICTURE,
    }
    merged = 0
    index = 0
    while index < len(children):
        current = children[index].resolve(document)
        if (
            not isinstance(current, TextItem)
            or current.label != DocItemLabel.TEXT
            or not current.text
            or not current.prov
            or current.text.rstrip().endswith((".", "!", "?", ":", ";"))
        ):
            index += 1
            continue

        candidate_index = index + 1
        while candidate_index < len(children):
            candidate = children[candidate_index].resolve(document)
            if isinstance(candidate, TextItem) and candidate.label == DocItemLabel.TEXT:
                if (
                    candidate.text
                    and candidate.prov
                    and candidate.prov[0].page_no > current.prov[-1].page_no
                    and candidate.text[0].islower()
                ):
                    current.text = f"{current.text.rstrip()} {candidate.text.lstrip()}"
                    current.orig = f"{current.orig.rstrip()} {candidate.orig.lstrip()}"
                    current.prov.extend(candidate.prov)
                    candidate.text = ""
                    candidate.orig = ""
                    merged += 1
                break
            label = getattr(candidate, "label", None)
            if label not in skippable_labels:
                break
            candidate_index += 1
        index += 1
    return merged


def normalize_document(document: DoclingDocument) -> dict[str, int]:
    """Normalize source text and hierarchy before export and chunking."""
    changed_text_items = 0
    for item in document.texts:
        cleaned = clean_extracted_text(item.text)
        if item.label == DocItemLabel.LIST_ITEM:
            cleaned = re.sub(r"^-\s*", "", cleaned)
        if cleaned != item.text:
            item.text = cleaned
            changed_text_items += 1
    title_labels_corrected = _normalize_title_block(document)
    table_layout_corrections = _repair_table_caption_links(document)
    paragraphs_merged = _merge_cross_page_paragraphs(document)
    return {
        "text_items_cleaned": changed_text_items,
        "title_labels_corrected": title_labels_corrected,
        "table_layout_corrections": table_layout_corrections,
        "cross_page_paragraphs_merged": paragraphs_merged,
    }


def normalize_exported_asset_paths(markdown_path: Path, json_path: Path) -> None:
    """Use portable POSIX-style relative asset paths on every operating system."""
    markdown = markdown_path.read_text(encoding="utf-8")
    markdown = re.sub(
        r"(!\[[^]]*\]\()([^)]+)(\))",
        lambda match: match.group(1) + match.group(2).replace("\\", "/") + match.group(3),
        markdown,
    )
    markdown_path.write_text(markdown, encoding="utf-8")

    payload = json.loads(json_path.read_text(encoding="utf-8"))

    def normalize_uri(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key == "uri" and isinstance(child, str) and not child.startswith("data:"):
                    value[key] = child.replace("\\", "/")
                else:
                    normalize_uri(child)
        elif isinstance(value, list):
            for child in value:
                normalize_uri(child)

    normalize_uri(payload)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _prepare_generated_output(output_dir: Path) -> None:
    """Clear only replaceable asset trees, including the former nested layout."""
    resolved_output = output_dir.resolve()

    def remove_tree(path: Path) -> None:
        resolved = path.resolve()
        if (
            path.exists()
            and resolved != resolved_output
            and resolved.is_relative_to(resolved_output)
        ):
            shutil.rmtree(resolved)

    remove_tree(output_dir / "assets")
    if not output_dir.is_absolute() and len(output_dir.parts) > 1:
        legacy_root = output_dir / output_dir.parts[0]
        legacy_assets = legacy_root.joinpath(*output_dir.parts[1:], "assets")
        if legacy_assets.is_dir():
            remove_tree(legacy_root)


def picture_description_options(
    model: str | None = None,
    max_tokens: int = 600,
) -> PictureDescriptionApiOptions | None:
    """Build Gemini's OpenAI-compatible picture-description configuration."""
    if not CONFIG.ENABLE_IMAGE_DESCRIPTIONS or not CONFIG.GEMINI_API_KEY:
        return None

    selected_model = model or _select_available_gemini_model()
    if selected_model is None:
        logger.warning("Gemini vision enrichment disabled: no configured model is available")
        return None

    classification_options = {}
    if CONFIG.ENABLE_PICTURE_CLASSIFICATION:
        classification_options = {
            "classification_deny": [
                PictureClassificationLabel.ICON,
                PictureClassificationLabel.LOGO,
                PictureClassificationLabel.SIGNATURE,
                PictureClassificationLabel.STAMP,
                PictureClassificationLabel.QR_CODE,
                PictureClassificationLabel.BAR_CODE,
            ],
            "classification_min_confidence": 0.70,
        }

    return PictureDescriptionApiOptions(
        url="https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        headers={
            "Authorization": f"Bearer {CONFIG.GEMINI_API_KEY}",
            "Content-Type": "application/json",
        },
        params={
            "model": selected_model,
            "max_tokens": max_tokens,
            "temperature": 0.1,
        },
        timeout=60,
        concurrency=2,
        scale=2.0,
        picture_area_threshold=0.04,
        prompt=FIGURE_PROMPT,
        provenance=f"gemini:{selected_model}",
        **classification_options,
    )


def _description_looks_truncated(text: str) -> bool:
    """Conservatively identify an API response cut off before sentence end."""
    normalized = text.strip()
    return bool(normalized) and not normalized.endswith((".", "!", "?"))


def _gemini_chat_content(payload: dict) -> str:
    """Return one completion's content without retries or caller-specific cleanup."""
    response = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        headers={
            "Authorization": f"Bearer {CONFIG.GEMINI_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=60,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def _retry_figure_description(
    document: DoclingDocument,
    picture: PictureItem,
    model: str,
) -> str | None:
    """Retry one incomplete description with a shorter, bounded response."""
    image = picture.get_image(document)
    if image is None:
        return None

    buffer = BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    image_url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )
    try:
        text = _gemini_chat_content(
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": FIGURE_RETRY_PROMPT},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    }
                ],
                "max_tokens": 400,
                "temperature": 0.1,
            },
        ).strip()
        return text if text and not _description_looks_truncated(text) else None
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as exc:
        logger.warning("Gemini figure-description retry failed: %s", exc)
        return None


def _retry_truncated_figure_descriptions(document: DoclingDocument) -> int:
    """Retry each apparently truncated Gemini description at most once."""
    model = _selected_gemini_model
    if not model or not CONFIG.GEMINI_API_KEY:
        return 0

    retried = 0
    for picture in document.pictures:
        description = picture.meta.description
        if description is None or not _description_looks_truncated(description.text):
            continue
        replacement = _retry_figure_description(document, picture, model)
        if replacement is not None:
            description.text = replacement
            retried += 1
    return retried


def _select_available_gemini_model() -> str | None:
    """Preflight model access once to avoid one noisy failure per paper figure."""
    global _selected_gemini_model, _gemini_model_checked
    if _gemini_model_checked:
        return _selected_gemini_model

    endpoint = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    headers = {
        "Authorization": f"Bearer {CONFIG.GEMINI_API_KEY}",
        "Content-Type": "application/json",
    }
    candidates = dict.fromkeys([
        CONFIG.GEMINI_VISION_MODEL,
        CONFIG.GEMINI_VISION_FALLBACK_MODEL,
    ])
    for candidate in candidates:
        if not candidate:
            continue
        try:
            response = requests.post(
                endpoint,
                headers=headers,
                json={
                    "model": candidate,
                    "messages": [{"role": "user", "content": "Reply OK"}],
                    "max_tokens": 8,
                },
                timeout=30,
            )
            if response.ok:
                _selected_gemini_model = candidate
                break
            logger.warning(
                "Gemini model %s preflight returned HTTP %s",
                candidate,
                response.status_code,
            )
        except requests.RequestException as exc:
            logger.warning("Gemini model %s preflight failed: %s", candidate, exc)

    # Cache successful selection for the worker lifetime. If every candidate is
    # temporarily unavailable, allow the next document to retry the preflight.
    _gemini_model_checked = _selected_gemini_model is not None
    return _selected_gemini_model


def _formula_looks_suspicious(latex: str) -> bool:
    """Flag likely formula-recognition errors for targeted visual validation."""
    compact = re.sub(r"\s+", " ", latex).strip()
    checks = (
        r"\\(?:bar|tilde)\s*\{\s*[ah]\s*\}",
        r"\\dot\s*\{\s*(?:\\mathbf\s*)?W\s*\}",
        r"\\bigoplus.*\\left\s*\\\|",
        r"\\left\s*\\\|.*\\bigoplus",
    )
    return any(re.search(pattern, compact, re.IGNORECASE) for pattern in checks)


def _clean_formula_response(value: str) -> str | None:
    """Accept only a small, balanced LaTeX expression from the validator."""
    cleaned = value.strip()
    cleaned = re.sub(r"^```(?:latex|tex)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.strip().strip("$").strip()
    cleaned = re.sub(r"^\\(?:begin\{equation\*?\}|\[)", "", cleaned).strip()
    cleaned = re.sub(r"(?:\\end\{equation\*?\}|\\\])$", "", cleaned).strip()
    if not cleaned or len(cleaned) > 4000 or "\n\n" in cleaned:
        return None
    depth = 0
    for index, character in enumerate(cleaned):
        if character == "{" and (index == 0 or cleaned[index - 1] != "\\"):
            depth += 1
        elif character == "}" and (index == 0 or cleaned[index - 1] != "\\"):
            depth -= 1
            if depth < 0:
                return None
    return cleaned if depth == 0 else None


def _formula_crop_data_url(pdf: pdfium.PdfDocument, item: TextItem) -> str | None:
    """Render a padded equation crop from Docling's PDF provenance."""
    if not item.prov:
        return None
    provenance = item.prov[0]
    page_index = provenance.page_no - 1
    if page_index < 0 or page_index >= len(pdf):
        return None

    page = pdf[page_index]
    bitmap = None
    try:
        page_width, page_height = page.get_size()
        scale = 3.0
        bitmap = page.render(scale=scale)
        image = bitmap.to_pil()
        bbox = provenance.bbox
        padding = 8.0
        left = max(0.0, bbox.l - padding)
        right = min(page_width, bbox.r + padding)
        if str(bbox.coord_origin.value).upper() == "BOTTOMLEFT":
            top = max(0.0, page_height - bbox.t - padding)
            bottom = min(page_height, page_height - bbox.b + padding)
        else:
            top = max(0.0, bbox.t - padding)
            bottom = min(page_height, bbox.b + padding)
        if right <= left or bottom <= top:
            return None
        crop = image.crop(
            tuple(round(value * scale) for value in (left, top, right, bottom))
        )
        buffer = BytesIO()
        crop.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    finally:
        if bitmap is not None:
            bitmap.close()
        page.close()


def validate_suspicious_formulas(
    pdf_path: Path,
    document: DoclingDocument,
) -> dict[str, int]:
    """Use equation crops to correct only suspicious Docling LaTeX outputs."""
    result = {"formulas_flagged": 0, "formulas_validated": 0, "formulas_corrected": 0}
    if not (
        CONFIG.ENABLE_FORMULA_VALIDATION
        and CONFIG.GEMINI_API_KEY
        and CONFIG.FORMULA_VALIDATION_MAX > 0
    ):
        return result
    model = _selected_gemini_model or _select_available_gemini_model()
    if not model:
        return result

    candidates = [
        item
        for item in document.texts
        if item.label == DocItemLabel.FORMULA
        and item.text.strip()
        and _formula_looks_suspicious(item.text)
    ][: CONFIG.FORMULA_VALIDATION_MAX]
    result["formulas_flagged"] = len(candidates)
    if not candidates:
        return result

    pdf = pdfium.PdfDocument(pdf_path)
    try:
        for item in candidates:
            image_url = _formula_crop_data_url(pdf, item)
            if image_url is None:
                continue
            try:
                content = _gemini_chat_content(
                    {
                        "model": model,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": FORMULA_VALIDATION_PROMPT + item.text,
                                    },
                                    {"type": "image_url", "image_url": {"url": image_url}},
                                ],
                            }
                        ],
                        "max_tokens": 700,
                        "temperature": 0.0,
                    },
                )
                proposed = _clean_formula_response(content)
                result["formulas_validated"] += 1
                if proposed is not None and proposed != item.text.strip():
                    item.text = proposed
                    item.orig = proposed
                    result["formulas_corrected"] += 1
            except (
                requests.RequestException,
                KeyError,
                IndexError,
                TypeError,
                ValueError,
            ) as exc:
                logger.warning("Gemini formula validation failed: %s", exc)
    finally:
        pdf.close()
    return result


def _paper_summary_source(document: DoclingDocument) -> str:
    """Build bounded evidence spanning main sections and extracted tables."""
    sections: list[list[str]] = [[]]
    allowed_labels = {
        DocItemLabel.TITLE,
        DocItemLabel.SECTION_HEADER,
        DocItemLabel.TEXT,
        DocItemLabel.LIST_ITEM,
        DocItemLabel.CAPTION,
    }
    for item in document.texts:
        if (
            item.label == DocItemLabel.SECTION_HEADER
            and item.text.strip().casefold() in {"references", "bibliography"}
        ):
            break
        if item.label not in allowed_labels or not item.text.strip():
            continue
        if item.label == DocItemLabel.SECTION_HEADER and sections[-1]:
            sections.append([])
        sections[-1].append(item.text.strip())

    section_texts = ["\n\n".join(section) for section in sections if section]
    table_texts = []
    for index, table in enumerate(document.tables, start=1):
        try:
            exported = table.export_to_markdown(document).strip()
        except Exception as exc:
            logger.debug("Could not export table %d for summary evidence: %s", index, exc)
            continue
        if exported:
            table_texts.append(f"Table {index}\n{exported}")

    text_evidence = "\n\n".join(section_texts)
    table_evidence = "\n\n".join(table_texts)
    limit = CONFIG.PAPER_SUMMARY_MAX_INPUT_CHARS
    combined = text_evidence
    if table_evidence:
        combined += "\n\nEXTRACTED TABLES\n\n" + table_evidence
    if len(combined) <= limit:
        return combined

    # Keep table results available even when a long paper requires section
    # sampling. Tables receive up to one third of the evidence budget.
    table_budget = min(len(table_evidence), limit // 3) if table_evidence else 0
    text_budget = limit - table_budget
    per_section = max(600, text_budget // max(len(section_texts), 1))
    sampled = [section[:per_section] for section in section_texts]
    source = "\n\n".join(sampled)[:text_budget]
    if table_budget:
        source += "\n\nEXTRACTED TABLES\n\n" + table_evidence[:table_budget]
    return source[:limit]


def generate_paper_summary(document: DoclingDocument) -> str | None:
    """Generate a separate, clearly labeled navigation summary with Gemini."""
    if not CONFIG.ENABLE_PAPER_SUMMARY or not CONFIG.GEMINI_API_KEY:
        return None
    model = _selected_gemini_model or _select_available_gemini_model()
    source = _paper_summary_source(document)
    if not model or not source:
        return None
    try:
        summary = _gemini_chat_content(
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": PAPER_SUMMARY_PROMPT + source,
                    }
                ],
                "max_tokens": 500,
                "temperature": 0.1,
            },
        ).strip()
        return summary or None
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as exc:
        logger.warning("Gemini paper-summary generation failed: %s", exc)
        return None


def pdf_pipeline_options(
    *,
    cuda: bool = False,
    enable_vision: bool = True,
    enable_ocr: bool = False,
) -> PdfPipelineOptions:
    """Configure adaptive extraction for digital, mixed and scanned PDFs."""
    description_options = picture_description_options() if enable_vision else None
    configured_device = CONFIG.DOCLING_DEVICE.lower()
    if cuda or configured_device == "cuda":
        device = AcceleratorDevice.CUDA
    elif configured_device == "cpu":
        device = AcceleratorDevice.CPU
    else:
        device = AcceleratorDevice.AUTO

    option_kwargs = {}
    if description_options is not None:
        option_kwargs["picture_description_options"] = description_options

    return PdfPipelineOptions(
        document_timeout=CONFIG.DOCLING_DOCUMENT_TIMEOUT,
        do_ocr=enable_ocr,
        ocr_options=OcrAutoOptions(
            lang=["en"],
            force_full_page_ocr=False,
            bitmap_area_threshold=0.10,
        ),
        do_table_structure=True,
        table_structure_options=TableStructureOptions(
            do_cell_matching=True,
            mode=TableFormerMode.ACCURATE,
        ),
        do_formula_enrichment=CONFIG.ENABLE_FORMULA_ENRICHMENT,
        do_picture_classification=(
            description_options is not None and CONFIG.ENABLE_PICTURE_CLASSIFICATION
        ),
        do_picture_description=description_options is not None,
        generate_picture_images=True,
        generate_table_images=True,
        generate_page_images=False,
        images_scale=2.0,
        enable_remote_services=description_options is not None,
        accelerator_options=AcceleratorOptions(
            num_threads=CONFIG.DOCLING_NUM_THREADS,
            device=device,
        ),
        **option_kwargs,
    )


def build_converter(
    *,
    cuda: bool = False,
    enable_vision: bool = True,
    enable_ocr: bool = False,
) -> DocumentConverter:
    options = pdf_pipeline_options(
        cuda=cuda,
        enable_vision=enable_vision,
        enable_ocr=enable_ocr,
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def inspect_text_layer(pdf_path: Path, minimum_chars: int = 50) -> dict:
    """Cheaply inspect embedded text before deciding whether OCR models are needed."""
    pdf = pdfium.PdfDocument(pdf_path)
    character_counts: list[int] = []
    try:
        for page_index in range(len(pdf)):
            page = pdf[page_index]
            text_page = page.get_textpage()
            try:
                character_counts.append(len(text_page.get_text_range().strip()))
            finally:
                text_page.close()
                page.close()
    finally:
        pdf.close()

    low_text_pages = [
        index + 1 for index, count in enumerate(character_counts) if count < minimum_chars
    ]
    ratio = len(low_text_pages) / max(len(character_counts), 1)
    return {
        "pages": len(character_counts),
        "character_counts": character_counts,
        "low_text_pages": low_text_pages,
        "low_text_ratio": ratio,
        "has_reliable_text_layer": not low_text_pages,
    }


def should_enable_ocr(pdf_path: Path) -> tuple[bool, dict]:
    mode = CONFIG.OCR_MODE.lower()
    if mode not in {"auto", "off", "force"}:
        raise ValueError("OCR_MODE must be one of: auto, off, force")
    analysis = inspect_text_layer(pdf_path)
    if mode == "force":
        return True, analysis
    if mode == "off":
        return False, analysis
    return not analysis["has_reliable_text_layer"], analysis


def _convert_with_vision_fallback(
    pdf_path: Path,
    *,
    cuda: bool,
    enable_ocr: bool,
) -> tuple[DoclingDocument, bool]:
    vision_requested = bool(CONFIG.ENABLE_IMAGE_DESCRIPTIONS and CONFIG.GEMINI_API_KEY)
    try:
        converter = build_converter(
            cuda=cuda,
            enable_vision=vision_requested,
            enable_ocr=enable_ocr,
        )
        return converter.convert(pdf_path).document, vision_requested
    except Exception as exc:
        if not vision_requested:
            raise
        logger.warning(
            "Vision enrichment failed for %s (%s); retrying without Gemini",
            pdf_path.name,
            exc,
        )
        converter = build_converter(cuda=cuda, enable_vision=False, enable_ocr=enable_ocr)
        return converter.convert(pdf_path).document, False


def _document_stats(document: DoclingDocument) -> dict:
    labels: dict[str, int] = {}
    for item in document.texts:
        label = str(item.label.value if hasattr(item.label, "value") else item.label)
        labels[label] = labels.get(label, 0) + 1
    return {
        "pages": len(document.pages),
        "text_items": len(document.texts),
        "tables": len(document.tables),
        "figures": len(document.pictures),
        "formulas": labels.get("formula", 0),
        "undecoded_formulas": sum(
            1
            for item in document.texts
            if item.label == DocItemLabel.FORMULA and not item.text.strip()
        ),
        "labels": labels,
    }


def _export_processed_document(
    document: DoclingDocument,
    output_dir: Path,
    artifacts_dir: Path,
    summary: str | None,
) -> tuple[Path, Path, Path | None]:
    """Export source artifacts and maintain the optional navigation summary."""
    markdown_path = output_dir / "document.md"
    json_path = output_dir / "document.json"
    summary_path = output_dir / "summary.md" if summary else None
    _prepare_generated_output(output_dir)
    document.save_as_markdown(
        markdown_path,
        artifacts_dir=artifacts_dir,
        image_mode=ImageRefMode.REFERENCED,
        include_annotations=True,
        escape_html=False,
    )
    document.save_as_json(
        json_path,
        artifacts_dir=artifacts_dir,
        image_mode=ImageRefMode.REFERENCED,
    )
    normalize_exported_asset_paths(markdown_path, json_path)
    if summary_path is not None:
        summary_path.write_text(
            "# AI-generated paper summary\n\n"
            "> Navigation aid generated from the extracted paper; verify claims "
            "against `document.md`.\n\n"
            f"{summary}\n",
            encoding="utf-8",
        )
    else:
        stale_summary = output_dir / "summary.md"
        if stale_summary.is_file():
            stale_summary.unlink()
    return markdown_path, json_path, summary_path


def process_pdf(
    pdf_path: Path,
    output_root: Path | None = None,
    *,
    cuda: bool = False,
) -> ProcessedDocument:
    """Parse one PDF and persist reproducible Docling JSON/Markdown artifacts."""
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"A readable PDF file is required: {pdf_path}")

    started = time.perf_counter()
    document_id = _file_sha256(pdf_path)
    output_dir = processed_output_directory(
        pdf_path,
        output_root,
        document_id=document_id,
    )
    artifacts_dir = Path("assets")
    output_dir.mkdir(parents=True, exist_ok=True)
    processing_metadata_path = output_dir / "processing.json"
    # This file is the completion marker used by resumable ingestion. Remove it
    # before starting so an interrupted rewrite is never mistaken for a valid cache.
    processing_metadata_path.unlink(missing_ok=True)

    enable_ocr, text_analysis = should_enable_ocr(pdf_path)
    logger.info(
        "Parsing %s with adaptive Docling pipeline (OCR=%s, low-text pages=%s)",
        pdf_path.name,
        enable_ocr,
        text_analysis["low_text_pages"],
    )
    document, vision_enriched = _convert_with_vision_fallback(
        pdf_path,
        cuda=cuda,
        enable_ocr=enable_ocr,
    )
    descriptions_retried = (
        _retry_truncated_figure_descriptions(document) if vision_enriched else 0
    )
    formula_validation_stats = validate_suspicious_formulas(pdf_path, document)
    normalization_stats = normalize_document(document)
    summary = generate_paper_summary(document)

    markdown_path, json_path, summary_path = _export_processed_document(
        document, output_dir, artifacts_dir, summary,
    )

    elapsed = time.perf_counter() - started
    stats = _document_stats(document)
    stats["ocr_enabled"] = enable_ocr
    stats["low_text_pages"] = text_analysis["low_text_pages"]
    stats["figure_descriptions_retried"] = descriptions_retried
    stats.update(formula_validation_stats)
    stats.update(normalization_stats)
    stats["summary_generated"] = summary_path is not None
    processing_metadata = {
        "schema_version": 1,
        "complete": True,
        "document_id": document_id,
        "source_file": pdf_path.name,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "processing_seconds": elapsed,
        "vision_enriched": vision_enriched,
        "stats": stats,
    }
    _write_json_atomically(processing_metadata_path, processing_metadata, ensure_ascii=False)
    logger.info(
        "Parsed %s in %.2fs: %d pages, %d tables, %d figures",
        pdf_path.name,
        elapsed,
        stats["pages"],
        stats["tables"],
        stats["figures"],
    )
    return ProcessedDocument(
        document_id=document_id,
        source_path=pdf_path,
        output_dir=output_dir,
        markdown_path=markdown_path,
        json_path=json_path,
        summary_path=summary_path,
        document=document,
        stats=stats,
        processing_seconds=elapsed,
        vision_enriched=vision_enriched,
    )


def process_pdfs(
    input_path: Path,
    output_path: Path,
    model: str | None = None,
    cuda: bool = False,
) -> list[Path]:
    """Batch compatibility entry point returning generated Markdown files."""
    del model
    input_path = Path(input_path)
    pdf_files = sorted(input_path.glob("*.pdf")) if input_path.exists() else []
    if not pdf_files:
        raise ValueError(f"No PDF files available: {input_path}")

    outputs: list[Path] = []
    for index, pdf_file in enumerate(pdf_files, start=1):
        logger.info("%d/%d Processing %s", index, len(pdf_files), pdf_file.name)
        try:
            outputs.append(process_pdf(pdf_file, output_path, cuda=cuda).markdown_path)
        except Exception:
            logger.exception("Failed to process %s", pdf_file.name)
    return outputs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    process_pdfs(Path("research-papers"), CONFIG.PROCESSED_DIR)
