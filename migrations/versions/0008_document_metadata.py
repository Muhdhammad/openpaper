"""Store bibliographic metadata on owned PDF records."""

from alembic import op
import sqlalchemy as sa

revision = "0008_document_metadata"
down_revision = "0007_paper_bookmarks"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("documents", sa.Column("bibliographic_metadata", sa.JSON(), nullable=True))


def downgrade():
    op.drop_column("documents", "bibliographic_metadata")
