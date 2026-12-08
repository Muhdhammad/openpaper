"""Store scholarly search metadata alongside optional verified arXiv versions."""

from alembic import op
import sqlalchemy as sa

revision = "0005_discovery_sources"
down_revision = "0004_openpaper_identity"
branch_labels = depends_on = None
table = "publication_candidates"


def upgrade():
    op.add_column(table, sa.Column("scholar_id", sa.String(40)))
    op.add_column(table, sa.Column("discovery_metadata", sa.JSON()))
    op.create_unique_constraint("uq_candidate_run_scholar", table, ["run_id", "scholar_id"])
    for field in ("arxiv_id", "published", "updated"):
        op.alter_column(table, field, nullable=True)


def downgrade():
    # PostgreSQL rejects the downgrade if any metadata-only records would be lost.
    for field in ("arxiv_id", "published", "updated"):
        op.alter_column(table, field, nullable=False)
    op.drop_constraint("uq_candidate_run_scholar", table, type_="unique")
    op.drop_column(table, "discovery_metadata")
    op.drop_column(table, "scholar_id")
