"""Store private bookmarks and retain imported paper metadata."""

from alembic import op
import sqlalchemy as sa

revision = "0007_paper_bookmarks"
down_revision = "0006_chat_metadata"
branch_labels = depends_on = None


def upgrade():
    op.add_column("publication_imports", sa.Column("paper_metadata", sa.JSON()))
    op.create_table(
        "paper_bookmarks",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("owner_id", sa.String(256), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("source_key", sa.String(112), nullable=False),
        sa.Column("paper_metadata", sa.JSON(), nullable=False),
        sa.Column("import_id", sa.String(36), sa.ForeignKey("publication_imports.id")),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("owner_id", "source_key", name="uq_bookmark_owner_source"),
    )
    op.create_index("ix_paper_bookmarks_owner_id", "paper_bookmarks", ["owner_id"])


def downgrade():
    op.drop_index("ix_paper_bookmarks_owner_id", table_name="paper_bookmarks")
    op.drop_table("paper_bookmarks")
    op.drop_column("publication_imports", "paper_metadata")
