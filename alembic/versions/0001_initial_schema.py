"""初始表结构：对话历史 + 专利文档 / 审查意见

Revision ID: 0001
Revises:
Create Date: 2026-12-06

手写而不是 autogenerate：每张表、每个约束和索引都对应 models.py / conversation.py 里的一处设计，
写完后用 `alembic check` 确认和模型完全一致。
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import ARRAY, JSONB

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

PK = sa.BigInteger().with_variant(sa.Integer(), "sqlite")
FK = sa.BigInteger().with_variant(sa.Integer(), "sqlite")
INT_LIST = sa.JSON().with_variant(ARRAY(sa.Integer()), "postgresql")
JSON_DOC = sa.JSON().with_variant(JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("role", sa.String(), nullable=False),
        sa.Column("content", sa.Text()),
        sa.Column("created_at", sa.DateTime()),
        sa.Column("status", sa.String(), nullable=False, server_default="ok"),
        sa.Column("sources", JSON_DOC),
        sa.Column("user_id", sa.BigInteger()),
        sa.CheckConstraint("status IN ('ok', 'failed')", name=op.f("ck_conversations_status")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_conversations")),
    )
    op.create_index("ix_conversations_session_id_id", "conversations", ["session_id", "id"])

    op.create_table(
        "documents",
        sa.Column("id", PK, primary_key=True),
        sa.Column("doc_type", sa.Text(), nullable=False),
        sa.Column("publication_number", sa.Text()),
        sa.Column("kind_code", sa.Text()),
        sa.Column("application_number", sa.Text()),
        sa.Column("title", sa.Text()),
        sa.Column("content_sha256", sa.Text(), nullable=False),
        sa.Column("original_filename", sa.Text()),
        sa.Column("status", sa.Text(), nullable=False, server_default="pending"),
        sa.Column("error_message", sa.Text()),
        sa.Column("chunk_count", sa.Integer()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.CheckConstraint("doc_type IN ('patent', 'office_action')", name=op.f("ck_documents_doc_type")),
        sa.CheckConstraint(
            "status IN ('pending', 'processing', 'done', 'failed')", name=op.f("ck_documents_status")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_documents")),
        sa.UniqueConstraint("content_sha256", name=op.f("uq_documents_content_sha256")),
        sa.UniqueConstraint("publication_number", name=op.f("uq_documents_publication_number")),
    )
    op.create_index(
        "ix_documents_unfinished",
        "documents",
        ["status"],
        postgresql_where=sa.text("status IN ('pending', 'processing')"),
    )

    op.create_table(
        "office_actions",
        sa.Column("id", PK, primary_key=True),
        sa.Column("document_id", FK, nullable=False),
        sa.Column("application_number", sa.Text(), nullable=False),
        sa.Column("issue_date", sa.Date()),
        sa.Column("oa_type", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(
            ["document_id"], ["documents.id"],
            name=op.f("fk_office_actions_document_id_documents"), ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_office_actions")),
        sa.UniqueConstraint("document_id", name=op.f("uq_office_actions_document_id")),
    )
    op.create_index("ix_office_actions_application_number", "office_actions", ["application_number"])

    op.create_table(
        "oa_citations",
        sa.Column("id", PK, primary_key=True),
        sa.Column("office_action_id", FK, nullable=False),
        sa.Column("ref_label", sa.Text(), nullable=False),
        sa.Column("ref_publication_number", sa.Text(), nullable=False),
        sa.Column("ref_document_id", FK),
        sa.ForeignKeyConstraint(
            ["office_action_id"], ["office_actions.id"],
            name=op.f("fk_oa_citations_office_action_id_office_actions"), ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["ref_document_id"], ["documents.id"],
            name=op.f("fk_oa_citations_ref_document_id_documents"), ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_oa_citations")),
        sa.UniqueConstraint(
            "office_action_id", "ref_label", name=op.f("uq_oa_citations_office_action_id_ref_label")
        ),
    )
    op.create_index("ix_oa_citations_ref_document_id", "oa_citations", ["ref_document_id"])

    op.create_table(
        "oa_findings",
        sa.Column("id", PK, primary_key=True),
        sa.Column("office_action_id", FK, nullable=False),
        sa.Column("claim_no", sa.Integer(), nullable=False),
        sa.Column("feature_text", sa.Text(), nullable=False),
        sa.Column("citation_id", FK, nullable=False),
        sa.Column("cited_paragraphs", INT_LIST, nullable=False),
        sa.CheckConstraint("claim_no > 0", name=op.f("ck_oa_findings_claim_no_positive")),
        sa.ForeignKeyConstraint(
            ["office_action_id"], ["office_actions.id"],
            name=op.f("fk_oa_findings_office_action_id_office_actions"), ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["citation_id"], ["oa_citations.id"],
            name=op.f("fk_oa_findings_citation_id_oa_citations"), ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_oa_findings")),
    )
    op.create_index("ix_oa_findings_office_action_id", "oa_findings", ["office_action_id"])
    op.create_index("ix_oa_findings_citation_id", "oa_findings", ["citation_id"])


def downgrade() -> None:
    # 按外键依赖的逆序删除
    op.drop_table("oa_findings")
    op.drop_table("oa_citations")
    op.drop_table("office_actions")
    op.drop_table("documents")
    op.drop_table("conversations")
