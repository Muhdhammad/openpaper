"""Small SQL outbox dispatcher, independent of long-running extraction workers."""

import logging
import time

from src.core.database import session_factory
from src.workers.jobs import dispatch_pending
from src.workers.acquisition import dispatch_imports
from src.core.config import CONFIG
from src.retrieval.vectordb import QdrantVDB
from src.workers.trash import purge_expired


def main() -> None:
    """Recover unpublished/stale jobs without requiring Redis to hold their state."""
    logging.basicConfig(level=logging.INFO)
    factory = session_factory()
    index = QdrantVDB(CONFIG.QDRANT_COLLECTION, CONFIG.EMBEDDING_DIMENSION, url=CONFIG.QDRANT_URL, api_key=CONFIG.QDRANT_API_KEY)
    next_cleanup = 0
    while True:
        try:
            dispatch_pending(factory)
            dispatch_imports(factory)
        except Exception:
            logging.exception("Dispatch cycle failed; retrying from durable SQL state")
        if time.monotonic() >= next_cleanup:
            try:
                purge_expired(factory, index)
            except Exception:
                logging.exception("Trash cleanup cycle failed")
            next_cleanup = time.monotonic() + 60
        time.sleep(5)


if __name__ == "__main__":
    main()
