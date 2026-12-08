"""Persist arXiv discovery, explicit approval and recoverable acquisition."""

from alembic import op
import sqlalchemy as sa

revision = "0003_publications"
down_revision = "0002_research_runs"
branch_labels = depends_on = None


def upgrade():
    """Backfill existing library runs and add owned versioned publication records."""
    op.add_column("research_runs", sa.Column("workflow", sa.String(16), nullable=False, server_default="library"))
    op.add_column("research_runs", sa.Column("flow_state", sa.JSON(), nullable=False, server_default=sa.text("'{}'")))
    op.alter_column("research_runs", "workflow", server_default=None)
    op.alter_column("research_runs", "flow_state", server_default=None)
    op.add_column("messages", sa.Column("context_snapshot", sa.JSON(), nullable=False, server_default=sa.text("'{}'")))
    op.alter_column("messages", "context_snapshot", server_default=None)
    op.create_table("publication_imports",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("owner_id", sa.String(256), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("arxiv_id", sa.String(100), nullable=False),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("job_id", sa.String(36), sa.ForeignKey("ingestion_jobs.id")),
        sa.Column("document_id", sa.String(36), sa.ForeignKey("documents.id")),
        sa.Column("extractor", sa.String(16), nullable=False),
        sa.Column("ingestion_profile", sa.String(64), nullable=False),
        sa.Column("source_path", sa.Text()),
        sa.Column("source_sha256", sa.String(64)),
        sa.Column("attempts", sa.Integer(), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("dispatched_at", sa.DateTime(timezone=True)),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("owner_id", "arxiv_id", name="uq_import_owner_version"),
    )
    op.create_index("ix_publication_imports_owner_id", "publication_imports", ["owner_id"])
    op.create_index("ix_publication_imports_status", "publication_imports", ["status"])
    op.create_table("publication_candidates",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("run_id", sa.String(36), sa.ForeignKey("research_runs.id"), nullable=False),
        sa.Column("arxiv_id", sa.String(100), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("abstract", sa.Text(), nullable=False),
        sa.Column("authors", sa.JSON(), nullable=False),
        sa.Column("published", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated", sa.DateTime(timezone=True), nullable=False),
        sa.Column("relevant", sa.Boolean(), nullable=False),
        sa.Column("import_id", sa.String(36), sa.ForeignKey("publication_imports.id")),
        sa.UniqueConstraint("run_id", "arxiv_id", name="uq_candidate_run_version"),
    )
    op.create_index("ix_publication_candidates_run_id", "publication_candidates", ["run_id"])


def downgrade():
    """Remove publication state only on an explicit operator schema rollback."""
    op.drop_table("publication_candidates")
    op.drop_table("publication_imports")
    op.drop_column("messages", "context_snapshot")
    op.drop_column("research_runs", "flow_state")
    op.drop_column("research_runs", "workflow")
