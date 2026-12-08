"""PostgreSQL graph state isolated from the application's Alembic tables."""

from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver
import psycopg
from psycopg.rows import dict_row
from sqlalchemy.engine import make_url

from src.core.config import CONFIG


@contextmanager
def postgres_checkpointer():
    """Open one resumable invocation's saver; schema setup is a deployment step."""
    uri = make_url(CONFIG.DATABASE_URL).set(drivername="postgresql").render_as_string(hide_password=False)
    with psycopg.connect(uri, autocommit=True, prepare_threshold=0, row_factory=dict_row,
                         connect_timeout=5, options="-c search_path=openpaper_agent") as connection:
        yield PostgresSaver(connection)


def setup_checkpoints():
    """Apply the pinned checkpointer's own versioned schema after Alembic."""
    with postgres_checkpointer() as saver:
        saver.setup()


def main():
    """Run application migrations, then initialize isolated graph checkpoints."""
    from alembic import command
    from alembic.config import Config

    command.upgrade(Config("alembic.ini"), "head")
    setup_checkpoints()


if __name__ == "__main__":
    main()
