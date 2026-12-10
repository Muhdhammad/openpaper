"""Track deletion time and readiness for recoverable papers."""

from alembic import op
import sqlalchemy as sa

revision = "0009_paper_trash"
down_revision = "0008_document_metadata"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("documents", sa.Column("deleted_at", sa.DateTime(timezone=True)))
    op.add_column("documents", sa.Column("trash_previous_status", sa.String(length=24)))
    op.create_index("ix_documents_deleted_at", "documents", ["deleted_at"])


def downgrade():
    op.drop_index("ix_documents_deleted_at", table_name="documents")
    op.drop_column("documents", "trash_previous_status")
    op.drop_column("documents", "deleted_at")
