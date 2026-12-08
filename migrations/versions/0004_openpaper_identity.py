"""Rename the checkpoint schema without moving or recreating its tables."""

from alembic import op

revision = "0004_openpaper_identity"
down_revision = "0003_publications"
branch_labels = depends_on = None


def upgrade():
    """Preserve existing research checkpoints under the OpenPaper name."""
    op.execute("ALTER SCHEMA paperforge_agent RENAME TO openpaper_agent")


def downgrade():
    """Restore the previous name while retaining all checkpoint records."""
    op.execute("ALTER SCHEMA openpaper_agent RENAME TO paperforge_agent")
