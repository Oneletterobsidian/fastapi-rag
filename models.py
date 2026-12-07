"""
models.py

专利场景的业务表。PostgreSQL 是事实来源：文档是否存在、处理到哪一步、
审查意见里写了什么，都以这里为准；Chroma 只存向量，坏了可以从这里重建。

    documents ──1:1── office_actions ──1:N── oa_citations ──N:1── documents（对比文件）
                            │                    ▲
                            └────1:N── oa_findings ─┘

类型说明：
- 主键用 BIGINT；SQLite 只有 INTEGER PRIMARY KEY 才会自增，所以测试环境下换成 Integer。
- cited_paragraphs 在 PG 上是 INT[]，SQLite 没有数组类型，测试环境下存成 JSON 列表。
"""

from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    Column,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY

from database import Base

PrimaryKey = BigInteger().with_variant(Integer, "sqlite")
ForeignKeyInt = BigInteger().with_variant(Integer, "sqlite")
IntList = JSON().with_variant(ARRAY(Integer), "postgresql")


class Document(Base):
    """所有上传的文件：专利全文、对比文件、审查意见通知书的原件。"""

    __tablename__ = "documents"

    id = Column(PrimaryKey, primary_key=True)
    doc_type = Column(Text, nullable=False)
    # 例如 CN112345678A；审查意见没有公开号，为空
    publication_number = Column(Text)
    # A = 申请公布，B = 授权公告。两者的权利要求往往不同，不能当成同一份去重
    kind_code = Column(Text)
    application_number = Column(Text)
    title = Column(Text)
    # 文件内容的 SHA-256：字节完全相同的重复上传直接返回已有记录（D19）
    content_sha256 = Column(Text, nullable=False)
    original_filename = Column(Text)
    status = Column(Text, nullable=False, default="pending", server_default="pending")
    # 例如「未提取到文字（可能是扫描件）」（D18）
    error_message = Column(Text)
    chunk_count = Column(Integer)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        CheckConstraint("doc_type IN ('patent', 'office_action')", name="doc_type"),
        CheckConstraint(
            "status IN ('pending', 'processing', 'done', 'failed')", name="status"
        ),
        UniqueConstraint("content_sha256"),
        # 唯一约束默认不比较 NULL，所以没有公开号的审查意见可以有多条
        UniqueConstraint("publication_number"),
        # 部分索引：只索引还没处理完的少数行，供定时任务找出卡住的文档重跑
        Index(
            "ix_documents_unfinished",
            "status",
            postgresql_where=text("status IN ('pending', 'processing')"),
        ),
    )


class OfficeAction(Base):
    """审查意见通知书。原件本身也是一条 documents 记录。"""

    __tablename__ = "office_actions"

    id = Column(PrimaryKey, primary_key=True)
    # 1:1：一份原件只对应一条审查意见；唯一约束同时提供了这一列的索引
    document_id = Column(
        ForeignKeyInt, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    application_number = Column(Text, nullable=False)
    issue_date = Column(Date)   # 发文日期
    oa_type = Column(Text)      # 例如「第一次审查意见通知书」
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())

    __table_args__ = (
        UniqueConstraint("document_id"),
        # 按申请号查这件申请的所有审查意见
        Index("ix_office_actions_application_number", "application_number"),
    )


class OACitation(Base):
    """审查意见引用的对比文件，记录「对比文件 1 → 公开号」的对应关系。"""

    __tablename__ = "oa_citations"

    id = Column(PrimaryKey, primary_key=True)
    office_action_id = Column(
        ForeignKeyInt, ForeignKey("office_actions.id", ondelete="CASCADE"), nullable=False
    )
    ref_label = Column(Text, nullable=False)               # 「对比文件 1」
    ref_publication_number = Column(Text, nullable=False)  # 审查意见里写明的公开号
    # 对比文件全文还没下载入库时为空；入库后回填
    ref_document_id = Column(
        ForeignKeyInt, ForeignKey("documents.id", ondelete="SET NULL")
    )

    __table_args__ = (
        # 同一份审查意见里「对比文件 1」只有一条；也提供了 office_action_id 的索引（最左前缀）
        UniqueConstraint("office_action_id", "ref_label"),
        # PG 不会自动给外键建索引。删除一篇文档时，ON DELETE SET NULL 要按这一列找引用它的行，
        # 没有索引就要全表扫描
        Index("ix_oa_citations_ref_document_id", "ref_document_id"),
    )


class OAFinding(Base):
    """审查员的逐条认定：权利要求 X 的特征 Y 被对比文件 N 的第几段公开。B 场景的标准答案。"""

    __tablename__ = "oa_findings"

    id = Column(PrimaryKey, primary_key=True)
    office_action_id = Column(
        ForeignKeyInt, ForeignKey("office_actions.id", ondelete="CASCADE"), nullable=False
    )
    claim_no = Column(Integer, nullable=False)
    feature_text = Column(Text, nullable=False)
    citation_id = Column(
        ForeignKeyInt, ForeignKey("oa_citations.id", ondelete="CASCADE"), nullable=False
    )
    # 说明书段落号，例如 [35, 36, 37] 表示 [0035]-[0037]
    cited_paragraphs = Column(IntList, nullable=False)

    __table_args__ = (
        CheckConstraint("claim_no > 0", name="claim_no_positive"),
        # 评估时取一份审查意见的全部认定
        Index("ix_oa_findings_office_action_id", "office_action_id"),
        # 删除一条引用时，ON DELETE CASCADE 要按这一列找到对应的认定
        Index("ix_oa_findings_citation_id", "citation_id"),
    )
