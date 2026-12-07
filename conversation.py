# conversation.py
from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    Column,
    DateTime,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB

from database import Base


class Conversation(Base):
    __tablename__ = "conversations"

    id         = Column(Integer, primary_key=True)
    session_id = Column(String, nullable=False)   # 会话 ID，区分不同对话
    role       = Column(String, nullable=False)   # "user" 或 "assistant"
    content    = Column(Text)                     # 消息内容
    created_at = Column(DateTime, default=func.now())

    # 调用失败时也把用户的问题存下来，标记为 failed，而不是直接丢掉（D10）
    status     = Column(String, nullable=False, default="ok", server_default="ok")
    # 本次回答引用的片段（公开号、段落号、距离等）；PG 上用 JSONB，SQLite 测试用 JSON
    sources    = Column(JSON().with_variant(JSONB, "postgresql"))
    # 预留：以后加用户表时再补外键约束；现在没有用户表，所以只是一个普通的可空列
    user_id    = Column(BigInteger)

    __table_args__ = (
        CheckConstraint("status IN ('ok', 'failed')", name="status"),
        # 服务 /chat 的历史查询：WHERE session_id = ? ORDER BY id DESC LIMIT 10。
        # 联合索引按 (session_id, id) 排好序，可以直接从索引里按顺序取前 10 条，不用再排序；
        # 它也覆盖「只按 session_id 查」的场景（最左前缀），所以原来的单列索引去掉了。
        Index("ix_conversations_session_id_id", "session_id", "id"),
    )
