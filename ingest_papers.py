"""Convenient entry point for the resumable OpenPaper ingestion CLI."""

from src.indexing.batch_ingestion import main


if __name__ == "__main__":
    raise SystemExit(main())
