"""Resumable terminal batch ingestion for research-paper PDFs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import requests
from tqdm import tqdm

from src.core.config import CONFIG
from src.processing.extraction import extraction_profile, ingestion_profile
from src.utils import file_sha256 as _file_sha256, write_json_atomically


DEFAULT_INPUT_DIR = Path("research-papers")
DEFAULT_MANIFEST = Path("data/ingestion/manifest.json")
SUCCESS_STATUSES = {"indexed", "completed_with_warnings", "already_indexed"}
_LOGGER_NAME = "__main__" if __name__ == "__main__" else "src.batch_ingestion"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: Path) -> str:
    """Hash locally, accepting paths and path strings as before."""
    return _file_sha256(Path(path))


def _atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomically(path, payload, ensure_ascii=False)


class ManifestStore:
    """Atomic, content-addressed record of every paper seen by the CLI."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {
                "schema_version": 1,
                "created_at": utc_now(),
                "updated_at": utc_now(),
                "papers": {},
            }
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Cannot read ingestion manifest {self.path}: {exc}") from exc
        if data.get("schema_version") != 1 or not isinstance(data.get("papers"), dict):
            raise RuntimeError(f"Unsupported ingestion manifest format: {self.path}")
        return data

    def get(self, document_id: str) -> dict[str, Any] | None:
        return self.data["papers"].get(document_id)

    def update(self, document_id: str, **updates: Any) -> dict[str, Any]:
        existing = self.data["papers"].get(document_id, {})
        record = {**existing, **updates, "document_id": document_id, "updated_at": utc_now()}
        self.data["papers"][document_id] = record
        self.data["updated_at"] = utc_now()
        _atomic_json_write(self.path, self.data)
        return record


class WarningCapture(logging.Handler):
    """Capture provider fallbacks and degraded enrichment for the manifest."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno != logging.WARNING:
            return
        message = record.getMessage().strip()
        if message and message not in self.messages:
            self.messages.append(message[:1000])


@dataclass(slots=True)
class Candidate:
    path: Path
    document_id: str
    force: bool = False


def discover_pdfs(input_path: Path, recursive: bool = False) -> list[tuple[Path, str]]:
    input_path = Path(input_path)
    if not input_path.is_dir():
        raise ValueError(f"PDF input directory does not exist: {input_path}")
    iterator = input_path.rglob("*") if recursive else input_path.iterdir()
    paths = sorted(
        (path for path in iterator if path.is_file() and path.suffix.lower() == ".pdf"),
        key=lambda item: str(item).casefold(),
    )
    if not paths:
        raise ValueError(f"No PDF files found in {input_path}")

    discovered: list[tuple[Path, str]] = []
    seen_ids: set[str] = set()
    for path in tqdm(paths, desc="Scanning PDFs", unit="paper"):
        document_id = file_sha256(path)
        if document_id in seen_ids:
            tqdm.write(f"Skipping duplicate content: {path.name}")
            continue
        seen_ids.add(document_id)
        discovered.append((path, document_id))
    return discovered


def _exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def classify_error(exc: BaseException, stage: str) -> dict[str, str]:
    chain = _exception_chain(exc)
    combined = " | ".join(str(item) for item in chain).lower()
    classes = " ".join(type(item).__name__.lower() for item in chain)
    if "cloudflareembeddingerror" in classes or "workers ai" in combined:
        service = "cloudflare_embeddings"
    elif stage == "embedding" and CONFIG.EMBEDDING_PROVIDER.lower() in {
        "cloudflare", "workers-ai", "workers_ai"
    }:
        service = "cloudflare_embeddings"
    elif stage == "indexing":
        service = "qdrant"
    elif "qdrant" in combined or any(name in classes for name in ("uploaderror", "collectioncreation")):
        service = "qdrant"
    elif "gemini" in combined or "generativelanguage" in combined:
        service = "gemini"
    elif "docling" in combined or stage == "parsing":
        service = "pdf_preprocessing"
    elif isinstance(exc, (OSError, IOError)):
        service = "filesystem"
    else:
        service = "pipeline"
    root = chain[-1]
    return {
        "service": service,
        "stage": stage,
        "type": type(exc).__name__,
        "message": str(exc)[:2000],
        "root_type": type(root).__name__,
        "root_cause": str(root)[:2000],
        "occurred_at": utc_now(),
    }


def is_transient_error(exc: BaseException) -> bool:
    if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
        return True
    combined = " | ".join(str(item) for item in _exception_chain(exc)).lower()
    permanent_markers = (
        "401",
        "403",
        "invalid api",
        "dimension",
        "unsupported",
        "no searchable chunks",
        "not a valid pdf",
    )
    if any(marker in combined for marker in permanent_markers):
        return False
    transient_markers = (
        "429",
        "timeout",
        "timed out",
        "temporarily",
        "connection",
        "unavailable",
        "502",
        "503",
        "504",
        "rate limit",
    )
    return any(marker in combined for marker in transient_markers)


def _prompt_text(label: str, default: str) -> str:
    value = input(f"{label} [{default}]: ").strip()
    return value or default


def _prompt_int(label: str, default: int, *, minimum: int = 0) -> int:
    while True:
        raw = input(f"{label} [{default}]: ").strip()
        if not raw:
            return default
        try:
            value = int(raw)
            if value >= minimum:
                return value
        except ValueError:
            pass
        print(f"Enter a whole number greater than or equal to {minimum}.")


def resolve_options(args: argparse.Namespace) -> argparse.Namespace:
    interactive = not args.non_interactive and sys.stdin.isatty()
    if interactive and args.input is None:
        args.input = Path(_prompt_text("PDF directory", str(DEFAULT_INPUT_DIR)))
    else:
        args.input = args.input or DEFAULT_INPUT_DIR
    if interactive and args.limit is None:
        args.limit = _prompt_int("Maximum papers for this run", 35, minimum=1)
    else:
        args.limit = 35 if args.limit is None else args.limit
    if interactive and args.batch_size is None:
        args.batch_size = _prompt_int("Papers per checkpoint batch", 5, minimum=1)
    else:
        args.batch_size = 5 if args.batch_size is None else args.batch_size
    if interactive and args.retries is None:
        args.retries = _prompt_int("Whole-paper retries for temporary failures", 1)
    else:
        args.retries = 1 if args.retries is None else args.retries
    return args


def configure_file_logging(log_path: Path) -> logging.Handler:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s: %(message)s"
    ))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    return handler


def select_candidates(
    discovered: list[tuple[Path, str]],
    *,
    manifest: ManifestStore,
    vectordb,
    limit: int,
    force: bool,
) -> tuple[list[Candidate], int]:
    """Skip only verified matching profiles; never silently replace another one."""
    candidates: list[Candidate] = []
    skipped = 0
    requested_profile = ingestion_profile(extraction_profile())
    for path, document_id in discovered:
        record = manifest.get(document_id)
        state = vectordb.document_index_status(document_id, requested_profile)
        indexed_chunks = state["indexed_chunks"] if state else 0
        if not force and state and state["complete"]:
            manifest.update(
                document_id,
                file_name=path.name,
                source_path=str(path.resolve()),
                status="already_indexed",
                stage="complete",
                chunks=indexed_chunks,
                ingestion_profile=requested_profile,
                extractor=CONFIG.PDF_EXTRACTOR,
                note="Verified matching ingestion profile and expected count in Qdrant",
            )
            skipped += 1
            continue

        resumable_partial = (
            record is not None
            and record.get("ingestion_profile") == requested_profile
            and record.get("status") not in SUCCESS_STATUSES
            and state is not None
            and state["profile_matches"]
        )
        if not force and indexed_chunks and not resumable_partial:
            raise ValueError(
                f"{path.name}: indexed profile is different, legacy, or incomplete; "
                "use --force for an intentional rebuild or a separate collection."
            )

        # A non-success manifest plus existing points indicates a previous partial
        # upload or interrupted run. Force replacement to avoid treating it as done.
        needs_replacement = force or (record is not None and indexed_chunks > 0)
        candidates.append(Candidate(path, document_id, needs_replacement))
        if len(candidates) >= limit:
            break
    return candidates, skipped


def _degradation_warnings(result: dict[str, Any], captured: list[str]) -> list[str]:
    """Distinguish parser limitations from failed optional Docling enrichment."""
    warnings = [*captured, *result.get("extraction_warnings", [])]
    if result.get("status") == "already_indexed":
        return list(dict.fromkeys(warnings))
    if result.get("extractor") == "grobid":
        return list(dict.fromkeys(warnings))
    if CONFIG.ENABLE_IMAGE_DESCRIPTIONS and CONFIG.GEMINI_API_KEY:
        if result.get("figures", 0) and not result.get("vision_enriched"):
            warnings.append("Gemini figure enrichment was unavailable; text ingestion continued.")
    if CONFIG.ENABLE_PAPER_SUMMARY and CONFIG.GEMINI_API_KEY:
        if not result.get("summary_generated"):
            warnings.append("The optional AI paper summary was not generated.")
    return list(dict.fromkeys(warnings))


def ingest_candidate(
    candidate: Candidate,
    *,
    run_id: str,
    batch_number: int,
    manifest: ManifestStore,
    dense_embed,
    sparse_embed,
    vectordb,
    retries: int,
    log_path: Path,
) -> dict[str, Any]:
    """Run one profiled paper with existing bounded retries and durable records."""
    from src.indexing.ingestion import ingest_pdf_to_qdrant

    previous = manifest.get(candidate.document_id) or {}
    history = list(previous.get("attempt_history") or [])
    force = candidate.force

    for retry_index in range(retries + 1):
        attempt_number = int(previous.get("attempts") or 0) + retry_index + 1
        attempt_started = utc_now()
        current_stage = "preparing"
        manifest.update(
            candidate.document_id,
            file_name=candidate.path.name,
            source_path=str(candidate.path.resolve()),
            status="processing",
            stage=current_stage,
            attempts=attempt_number,
            active_run_id=run_id,
            batch_number=batch_number,
            last_attempt_started_at=attempt_started,
            error=None,
            log_file=str(log_path),
            extractor=CONFIG.PDF_EXTRACTOR,
            ingestion_profile=ingestion_profile(extraction_profile()),
        )

        progress_bar = tqdm(
            total=100,
            desc=f"  {candidate.path.name[:38]}",
            unit="%",
            leave=False,
        )

        def progress(stage: str, percent: int, message: str) -> None:
            nonlocal current_stage
            current_stage = stage
            progress_bar.update(max(0, percent - progress_bar.n))
            progress_bar.set_postfix_str(f"{stage}: {message[:42]}")
            manifest.update(candidate.document_id, stage=stage, message=message)

        warning_capture = WarningCapture()
        logging.getLogger().addHandler(warning_capture)
        try:
            result = ingest_pdf_to_qdrant(
                candidate.path,
                file_name=candidate.path.name,
                dense_embed=dense_embed,
                sparse_embed=sparse_embed,
                vectordb=vectordb,
                progress_callback=progress,
                force=force,
                reuse_processed=True,
            ).to_dict()
            warnings = _degradation_warnings(result, warning_capture.messages)
            final_status = "completed_with_warnings" if warnings else result["status"]
            completed_at = utc_now()
            history.append({
                "attempt": attempt_number,
                "run_id": run_id,
                "started_at": attempt_started,
                "completed_at": completed_at,
                "status": final_status,
                "stage": "complete",
                "warnings": warnings,
            })
            # Identity is positional and final status is chosen above. Avoid
            # duplicate keyword arguments from the serialized ingestion result.
            result_fields = {key: value for key, value in result.items() if key not in {"document_id", "status"}}
            record = manifest.update(
                candidate.document_id,
                **result_fields,
                status=final_status,
                stage="complete",
                message=f"Indexed {result['chunks']} chunks",
                completed_at=completed_at,
                warnings=warnings,
                error=None,
                attempt_history=history,
                qdrant_collection=CONFIG.QDRANT_COLLECTION,
                embedding_provider=CONFIG.EMBEDDING_PROVIDER,
                embedding_model=(
                    CONFIG.CLOUDFLARE_EMBEDDING_MODEL
                    if CONFIG.EMBEDDING_PROVIDER.lower() in {"cloudflare", "workers-ai", "workers_ai"}
                    else CONFIG.EMBEDDING_MODEL
                ),
                gemini_model=CONFIG.GEMINI_VISION_MODEL,
            )
            progress_bar.update(max(0, 100 - progress_bar.n))
            return record
        except KeyboardInterrupt:
            error = classify_error(KeyboardInterrupt("Interrupted by user"), current_stage)
            history.append({
                "attempt": attempt_number,
                "run_id": run_id,
                "started_at": attempt_started,
                "completed_at": utc_now(),
                "status": "interrupted",
                "stage": current_stage,
                "error": error,
            })
            manifest.update(
                candidate.document_id,
                status="interrupted",
                stage=current_stage,
                error=error,
                attempt_history=history,
            )
            raise
        except Exception as exc:
            error = classify_error(exc, current_stage)
            logging.getLogger(_LOGGER_NAME).error(
                "Paper failed: %s\n%s",
                candidate.path,
                traceback.format_exc(),
            )
            history.append({
                "attempt": attempt_number,
                "run_id": run_id,
                "started_at": attempt_started,
                "completed_at": utc_now(),
                "status": "failed",
                "stage": current_stage,
                "error": error,
                "warnings": warning_capture.messages,
            })
            record = manifest.update(
                candidate.document_id,
                status="failed",
                stage=current_stage,
                message=error["message"],
                error=error,
                warnings=warning_capture.messages,
                attempt_history=history,
            )
            can_retry = retry_index < retries and is_transient_error(exc)
            if not can_retry:
                return record
            delay = min(10 * (2 ** retry_index), 60)
            tqdm.write(
                f"Temporary {error['service']} failure for {candidate.path.name}; "
                f"retrying in {delay}s."
            )
            time.sleep(delay)
            # Clean a partial Qdrant upload and reuse completed PDF artifacts.
            force = True
        finally:
            logging.getLogger().removeHandler(warning_capture)
            progress_bar.close()

    return manifest.get(candidate.document_id) or {}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess, chunk, embed and ingest a resumable batch of PDFs.",
    )
    parser.add_argument("--input", type=Path, help="Directory containing PDFs")
    parser.add_argument("--limit", type=int, help="Maximum papers to process (default: 35)")
    parser.add_argument("--batch-size", type=int, help="Checkpoint batch size (default: 5)")
    parser.add_argument("--retries", type=int, help="Retries for transient whole-paper failures")
    parser.add_argument(
        "--batch-delay",
        type=int,
        default=0,
        help="Seconds to pause between batches",
    )
    parser.add_argument("--recursive", action="store_true", help="Search nested PDF folders")
    parser.add_argument("--force", action="store_true", help="Reprocess verified indexed papers")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Persistent ingestion manifest",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Use flags/defaults without asking questions",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    args = resolve_options(args)
    if args.limit < 1 or args.batch_size < 1 or args.retries < 0 or args.batch_delay < 0:
        raise ValueError("Limit/batch size must be positive; retries/delay cannot be negative")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    base_dir = args.manifest.parent
    log_path = base_dir / "logs" / f"{run_id}.log"
    run_path = base_dir / "runs" / f"{run_id}.json"
    file_handler = configure_file_logging(log_path)
    manifest = ManifestStore(args.manifest)
    run_record: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "starting",
        "started_at": utc_now(),
        "input_directory": str(args.input.resolve()),
        "limit": args.limit,
        "batch_size": args.batch_size,
        "retries": args.retries,
        "batch_delay_seconds": args.batch_delay,
        "manifest": str(args.manifest),
        "log_file": str(log_path),
        "providers": {
            "extractor": CONFIG.PDF_EXTRACTOR,
            "ingestion_profile": ingestion_profile(extraction_profile()),
            "embedding": CONFIG.EMBEDDING_PROVIDER,
            "embedding_model": (
                CONFIG.CLOUDFLARE_EMBEDDING_MODEL
                if CONFIG.EMBEDDING_PROVIDER.lower() in {"cloudflare", "workers-ai", "workers_ai"}
                else CONFIG.EMBEDDING_MODEL
            ),
            "qdrant_collection": CONFIG.QDRANT_COLLECTION,
            "gemini_model": CONFIG.GEMINI_VISION_MODEL,
        },
        "papers": [],
    }
    _atomic_json_write(run_path, run_record)

    print("\nOpenPaper batch ingestion")
    print(f"  Input:       {args.input}")
    print(f"  Run limit:   {args.limit} papers")
    print(f"  Batch size:  {args.batch_size} (sequential processing)")
    print(f"  Manifest:    {args.manifest}")
    print(f"  Log:         {log_path}\n")

    try:
        print("Initializing embedding models and checking Qdrant...")
        from src.indexing.ingestion import build_dependencies

        dense_embed, sparse_embed, vectordb = build_dependencies()
        discovered = discover_pdfs(args.input, recursive=args.recursive)
        candidates, skipped = select_candidates(
            discovered,
            manifest=manifest,
            vectordb=vectordb,
            limit=args.limit,
            force=args.force,
        )
        print(
            f"Found {len(discovered)} unique PDFs; {skipped} already complete; "
            f"{len(candidates)} selected."
        )
        run_record.update({
            "status": "running",
            "discovered": len(discovered),
            "already_complete": skipped,
            "selected": len(candidates),
        })
        _atomic_json_write(run_path, run_record)
        if not candidates:
            run_record.update({"status": "complete", "completed_at": utc_now()})
            _atomic_json_write(run_path, run_record)
            print("Nothing to ingest; every discovered paper is already verified in Qdrant.")
            return 0

        counts = {"indexed": 0, "completed_with_warnings": 0, "failed": 0, "already_indexed": 0}
        overall = tqdm(total=len(candidates), desc="Papers", unit="paper")
        for batch_start in range(0, len(candidates), args.batch_size):
            batch = candidates[batch_start:batch_start + args.batch_size]
            batch_number = batch_start // args.batch_size + 1
            batch_total = (len(candidates) + args.batch_size - 1) // args.batch_size
            tqdm.write(f"\nBatch {batch_number}/{batch_total}: {len(batch)} paper(s)")
            for candidate in batch:
                tqdm.write(f"Starting {candidate.path.name}")
                record = ingest_candidate(
                    candidate,
                    run_id=run_id,
                    batch_number=batch_number,
                    manifest=manifest,
                    dense_embed=dense_embed,
                    sparse_embed=sparse_embed,
                    vectordb=vectordb,
                    retries=args.retries,
                    log_path=log_path,
                )
                status = record.get("status", "failed")
                counts[status] = counts.get(status, 0) + 1
                run_record["papers"].append({
                    "document_id": candidate.document_id,
                    "file_name": candidate.path.name,
                    "batch": batch_number,
                    "status": status,
                    "chunks": record.get("chunks", 0),
                    "error": record.get("error"),
                })
                run_record["counts"] = counts
                _atomic_json_write(run_path, run_record)
                overall.update(1)
                overall.set_postfix(counts)
            if batch_start + args.batch_size < len(candidates) and args.batch_delay:
                tqdm.write(f"Batch checkpoint saved; pausing {args.batch_delay}s.")
                time.sleep(args.batch_delay)
        overall.close()

        failed = counts.get("failed", 0)
        run_record.update({
            "status": "complete_with_failures" if failed else "complete",
            "completed_at": utc_now(),
            "counts": counts,
        })
        _atomic_json_write(run_path, run_record)
        print("\nRun finished")
        print(f"  Indexed:     {counts.get('indexed', 0)}")
        print(f"  Warnings:    {counts.get('completed_with_warnings', 0)}")
        print(f"  Failed:      {failed}")
        print(f"  Run report:  {run_path}")
        print(f"  Full log:    {log_path}")
        return 1 if failed else 0
    except KeyboardInterrupt:
        run_record.update({"status": "interrupted", "completed_at": utc_now()})
        _atomic_json_write(run_path, run_record)
        print(f"\nInterrupted safely. Resume by running the same command. Report: {run_path}")
        return 130
    except Exception as exc:
        logging.getLogger(_LOGGER_NAME).exception("Batch ingestion failed before completion")
        run_record.update({
            "status": "failed",
            "completed_at": utc_now(),
            "fatal_error": classify_error(exc, "initialization"),
        })
        _atomic_json_write(run_path, run_record)
        print(f"\nPipeline initialization failed: {exc}")
        print(f"Details: {log_path}")
        return 2
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


def main() -> int:
    return run(build_parser().parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
