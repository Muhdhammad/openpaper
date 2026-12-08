"""SQL sessions and shared PostgreSQL locks for API, workers and CLI writers."""

from contextlib import contextmanager
from functools import lru_cache
from hashlib import sha256

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from src.core.config import CONFIG


class Base(DeclarativeBase):
    """Common metadata registry; schema changes are applied through Alembic."""


@lru_cache(maxsize=4)
def database_engine(url: str):
    """Build a pooled engine without silently falling back to a local database."""
    if not url.startswith("postgresql+psycopg://"):
        raise RuntimeError("Set DATABASE_URL to a postgresql+psycopg:// connection URL")
    return create_engine(url, pool_pre_ping=True, pool_recycle=1800, connect_args={"connect_timeout": 5})


def session_factory():
    """Create short-lived sessions shared by all application entry points."""
    return sessionmaker(database_engine(CONFIG.DATABASE_URL), expire_on_commit=False)


def lock_key(name: str) -> int:
    """Map a namespaced resource to PostgreSQL's signed bigint lock space."""
    return int.from_bytes(sha256(name.encode()).digest()[:8], "big", signed=True)


@contextmanager
def advisory_lock(name: str, *, shared: bool = False, wait: bool = True):
    """Hold a process-independent lock until completion or connection loss.

    A dedicated autocommit connection avoids tying a long extraction task to an
    open business transaction. Session locks disappear if a worker crashes.
    """
    engine = database_engine(CONFIG.DATABASE_URL)
    suffix = "_shared" if shared else ""
    function = f"pg_advisory_lock{suffix}" if wait else f"pg_try_advisory_lock{suffix}"
    with engine.connect().execution_options(isolation_level="AUTOCOMMIT") as connection:
        connection.execute(text("SELECT set_config('statement_timeout', :timeout, false)"), {"timeout": f"{CONFIG.INGESTION_LOCK_TIMEOUT}s"})
        key = lock_key(name)
        acquired = connection.execute(text(f"SELECT {function}(:key)"), {"key": key}).scalar()
        if not wait and not acquired:
            yield False
            return
        try:
            yield True
        finally:
            connection.execute(text(f"SELECT pg_advisory_unlock{suffix}(:key)"), {"key": key})


@contextmanager
def index_lock(index, *, shared: bool = False):
    """Coordinate vector reads/replacements, including legacy CLI ingestion.

    An in-memory Qdrant is isolated within one test process. Remote collections
    require the same DATABASE_URL in API, workers and CLI; no unlocked fallback
    is used when the coordination database is absent.
    """
    from qdrant_client.local.qdrant_local import QdrantLocal

    if isinstance(getattr(index.client, "_client", None), QdrantLocal):
        yield
        return
    # The collection name, rather than its URL alias, must match host/container clients.
    with advisory_lock(f"openpaper:index:{index.collection_name}", shared=shared):
        yield
