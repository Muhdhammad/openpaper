"""Persist conversation stars and preserve explicitly renamed titles."""

from alembic import op
import sqlalchemy as sa

revision = "0006_chat_metadata"
down_revision = "0005_discovery_sources"
branch_labels = depends_on = None


def upgrade():
    op.add_column("chats", sa.Column("starred", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.add_column("chats", sa.Column("title_edited", sa.Boolean(), nullable=False, server_default=sa.false()))


def downgrade():
    op.drop_column("chats", "title_edited")
    op.drop_column("chats", "starred")
