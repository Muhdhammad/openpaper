"""Small SQL outbox dispatcher, independent of long-running extraction workers."""

import logging
import time

from src.core.database import session_factory
from src.workers.jobs import dispatch_pending
from src.workers.acquisition import dispatch_imports


def main() -> None:
    """Recover unpublished/stale jobs without requiring Redis to hold their state."""
    logging.basicConfig(level=logging.INFO)
    factory = session_factory()
    while True:
        try:
            dispatch_pending(factory)
            dispatch_imports(factory)
        except Exception:
            logging.exception("Dispatch cycle failed; retrying from durable SQL state")
        time.sleep(5)


if __name__ == "__main__":
    main()
