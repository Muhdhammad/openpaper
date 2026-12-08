"""Trusted operator tools for importing an existing local corpus for one owner."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
from uuid import uuid4

from src.core.config import CONFIG
from src.core.database import session_factory
from src.utils import file_sha256
from src.workers.jobs import publish_job, reserve_upload


def main() -> None:
    """Queue local PDFs as owned jobs; no unauthenticated HTTP import is exposed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner-id", required=True, help="Verified Clerk user_... subject chosen by the operator")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not args.owner_id.startswith("user_") or len(args.owner_id) > 256:
        parser.error("Expected an explicit Clerk user_... subject")
    files = sorted(args.input.glob("*.pdf")) if args.input.is_dir() else [args.input]
    if not files or any(not path.is_file() or path.suffix.lower() != ".pdf" for path in files):
        parser.error("Input must contain readable PDFs")
    folder = CONFIG.UPLOAD_DIR / sha256(args.owner_id.encode()).hexdigest()[:24]
    folder.mkdir(parents=True, exist_ok=True)
    factory = session_factory()
    for pdf in files:
        if pdf.stat().st_size > CONFIG.MAX_UPLOAD_MB * 1024 * 1024:
            print(f"Skipped oversized PDF: {pdf.name}")
            continue
        with pdf.open("rb") as handle:
            if handle.read(5) != b"%PDF-":
                print(f"Skipped invalid PDF: {pdf.name}")
                continue
        destination = folder / f"{uuid4()}.pdf"
        shutil.copyfile(pdf, destination)
        keep = False
        try:
            digest = file_sha256(destination)
            with factory() as db:
                job, paper, keep = reserve_upload(db, args.owner_id, digest, destination, pdf.name, args.force)
                print(f"{pdf.name}: job {job.id} ({job.status})")
                if keep:
                    try:
                        publish_job(job.id)
                    except Exception:
                        print("Queue unavailable; the dispatcher will deliver the saved job.")
        finally:
            if not keep:
                destination.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
