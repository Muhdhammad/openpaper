"""Own bounded research runs and isolate LangGraph's checkpoint schema."""

from alembic import op
import sqlalchemy as sa

revision = "0002_research_runs"
down_revision = "0001_private_workspace"
branch_labels = depends_on = None


def upgrade():
    """Add application records; the pinned saver initializes its own tables."""
    op.execute("CREATE SCHEMA paperforge_agent")
    op.create_table("research_runs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("owner_id", sa.String(256), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("chat_id", sa.String(36), sa.ForeignKey("chats.id"), nullable=False),
        sa.Column("request_id", sa.String(36), nullable=False),
        sa.Column("request_payload", sa.JSON(), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("document_scope", sa.JSON(), nullable=False),
        sa.Column("history", sa.JSON(), nullable=False),
        sa.Column("model", sa.String(128), nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False),
        sa.Column("model_calls", sa.Integer(), nullable=False),
        sa.Column("tool_calls", sa.Integer(), nullable=False),
        sa.Column("model_limit", sa.Integer(), nullable=False),
        sa.Column("tool_limit", sa.Integer(), nullable=False),
        sa.Column("deadline", sa.DateTime(timezone=True), nullable=False),
        sa.Column("result", sa.JSON(), nullable=True),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("elapsed_ms", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("owner_id", "request_id", name="uq_research_owner_request"),
    )
    op.create_index("ix_research_runs_owner_id", "research_runs", ["owner_id"])
    op.create_index("ix_research_runs_chat_id", "research_runs", ["chat_id"])
    op.create_table("research_tool_calls",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("run_id", sa.String(36), sa.ForeignKey("research_runs.id"), nullable=False),
        sa.Column("call_id", sa.String(160), nullable=False),
        sa.Column("name", sa.String(80), nullable=False),
        sa.Column("arguments", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("output", sa.JSON(), nullable=True),
        sa.Column("elapsed_ms", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("run_id", "call_id", name="uq_research_tool_call"),
    )
    op.create_index("ix_research_tool_calls_run_id", "research_tool_calls", ["run_id"])


def downgrade():
    """Remove research state only when an operator explicitly rolls back schema."""
    op.drop_table("research_tool_calls")
    op.drop_table("research_runs")
    op.execute("DROP SCHEMA paperforge_agent CASCADE")
