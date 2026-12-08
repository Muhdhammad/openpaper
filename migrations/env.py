"""Run versioned schema changes with credentials supplied only by configuration."""

from alembic import context
from src.core.config import CONFIG
from src.core.database import Base, database_engine
from src.core import models  # Register ORM metadata for schema drift checks.


def run_migrations() -> None:
    """Support deployment upgrades and offline SQL generation without key logging."""
    if context.is_offline_mode():
        context.configure(url=CONFIG.DATABASE_URL, target_metadata=Base.metadata, literal_binds=True)
        with context.begin_transaction():
            context.run_migrations()
    else:
        with database_engine(CONFIG.DATABASE_URL).connect() as connection:
            context.configure(connection=connection, target_metadata=Base.metadata, compare_type=True)
            with context.begin_transaction():
                context.run_migrations()


run_migrations()
