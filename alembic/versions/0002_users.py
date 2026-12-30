"""users table and research_jobs.user_id (owner)

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-20
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("github_id", sa.BigInteger(), unique=True),
        sa.Column("login", sa.String(100), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    # Existing jobs keep user_id NULL: reachable only in local mode, never by signed-in users.
    # Batch mode so SQLite (which can't ALTER a constraint in place) gets the foreign key too.
    with op.batch_alter_table("research_jobs") as batch:
        batch.add_column(sa.Column("user_id", sa.Integer(), nullable=True))
        batch.create_foreign_key("fk_research_jobs_user_id", "users", ["user_id"], ["id"])
        batch.create_index("ix_research_jobs_user_id", ["user_id"])


def downgrade() -> None:
    with op.batch_alter_table("research_jobs") as batch:
        batch.drop_index("ix_research_jobs_user_id")
        batch.drop_constraint("fk_research_jobs_user_id", type_="foreignkey")
        batch.drop_column("user_id")
    op.drop_table("users")
