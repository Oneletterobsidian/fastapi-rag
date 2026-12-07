"""
tasks.py

Celery 应用和文档处理任务：解析 → 切块 → embedding → 写入 Chroma。

可靠性设计（对应第 1 天的 D18、D21、D22）：
- acks_late：任务执行完才确认消息，worker 崩溃时消息会被重新投递（至少一次）。
- 因为可能被执行两次，任务必须幂等：
  - chunk id 由文档 id 派生，写入前先删除这篇文档的旧向量；
  - 用条件更新「抢占」文档（pending → processing），同一时刻只有一个 worker 在处理；
  - 删除上传文件放到最后，只在成功时执行。失败时保留文件，可以重试。
- 文档状态以 PostgreSQL 为准。Chroma 写成功、但状态没来得及改成 done 时，
  文档会停在 processing；超过 STALE_AFTER 后允许重新抢占，重跑也不会产生重复向量。
"""

import os
from datetime import datetime, timedelta, timezone

from celery import Celery
from sqlalchemy import or_, update

from database import SessionLocal
from doc_utils import parse_document
from document_store import stored_path
from models import Document
from patent_chunker import chunk_document
from rag_core import collection, embed_model

celery_app = Celery(
    "fastapi_learn",
    broker=os.getenv("CELERY_BROKER_URL", "redis://redis:6379/0"),
    backend=os.getenv("CELERY_RESULT_BACKEND", "redis://redis:6379/0"),
)
celery_app.conf.update(
    task_acks_late=True,
    # 子进程被强制杀掉（OOM、kill -9）时，把消息退回队列，而不是当作已完成
    task_reject_on_worker_lost=True,
    # 开启 acks_late 后，预取的消息在确认前一直被这个 worker 占着；每次只取一条
    worker_prefetch_multiplier=1,
    # Redis 做 broker 时，取走但没确认的消息要过了可见性超时才会重新投递给别的 worker。
    # worker 被 kill 后，任务最快也要等这么久才能恢复。它必须大于最长的任务执行时间，
    # 否则任务还没跑完就会被重复投递。
    broker_transport_options={
        "visibility_timeout": int(os.getenv("CELERY_VISIBILITY_TIMEOUT", "3600")),
    },
)

# 处于 processing 超过这么久，认为上一个 worker 已经死掉，允许重新抢占。
# 要和上面的可见性超时配合：消息重新投递时，文档如果还没到这个时间，会被跳过，
# 所以它应该不大于可见性超时，同时大于最长的任务执行时间。
STALE_AFTER = timedelta(minutes=int(os.getenv("DOC_STALE_MINUTES", "30")))


def chunk_ids(document_id: int, count: int) -> list[str]:
    """确定性的 chunk id：同一篇文档重跑，id 不变。"""
    return [f"doc{document_id}_{i}" for i in range(count)]


def claim_document(db, document_id: int) -> bool:
    """条件更新：只有 pending，或者 processing 但已超时的文档才能被抢占。

    UPDATE 本身是原子的，两个 worker 同时执行时只有一个能更新到这一行。
    """
    now = datetime.now(timezone.utc)
    result = db.execute(
        update(Document)
        .where(
            Document.id == document_id,
            or_(
                Document.status == "pending",
                (Document.status == "processing") & (Document.updated_at < now - STALE_AFTER),
            ),
        )
        .values(status="processing", updated_at=now)
    )
    db.commit()
    return result.rowcount == 1


def _finish(db, document_id: int, **fields) -> None:
    db.execute(
        update(Document)
        .where(Document.id == document_id)
        .values(updated_at=datetime.now(timezone.utc), **fields)
    )
    db.commit()


@celery_app.task(bind=True, name="process_document")
def process_document_task(self, document_id: int):
    with SessionLocal() as db:
        if not claim_document(db, document_id):
            # 已处理完、正在被别的 worker 处理，或者文档不存在：什么都不做
            return {"document_id": document_id, "skipped": True}

        doc = db.get(Document, document_id)
        path = stored_path(doc.content_sha256, doc.original_filename)
        try:
            text = parse_document(path)

            # D18：扫描版 PDF 等提取不出文字，直接标记失败，不去调用 embedding
            if not text.strip():
                _finish(
                    db, document_id, status="failed", chunk_count=0,
                    error_message="未提取到文字（可能是扫描件，暂不支持 OCR）",
                )
                return {"document_id": document_id, "status": "failed"}

            # 专利按权利要求和段落号切分；识别不出结构时退回固定长度（D3）
            chunks = chunk_document(text, doc.doc_type)
            texts = [c.text for c in chunks]
            embeddings = embed_model.encode(texts, normalize_embeddings=True).tolist()

            base = {"document_id": document_id, "source": doc.original_filename}
            if doc.publication_number:
                base["publication_number"] = doc.publication_number

            # 幂等写入：先删掉这篇文档的旧向量，再写入。不能只靠 upsert：
            # 如果这次切出的块比上次少，上次多出来的块会残留在库里
            collection.delete(where={"document_id": document_id})
            collection.add(
                ids=chunk_ids(document_id, len(chunks)),
                documents=texts,
                embeddings=embeddings,
                metadatas=[{**base, **c.metadata, "chunk_index": i} for i, c in enumerate(chunks)],
            )

            _finish(db, document_id, status="done", chunk_count=len(chunks), error_message=None)
        except Exception as exc:
            db.rollback()
            _finish(
                db, document_id, status="failed",
                error_message=f"{type(exc).__name__}: {exc}"[:500],
            )
            raise

    # 只有成功才删除上传文件；失败时保留，供 POST /documents/{id}/retry 重跑（D21）
    if os.path.exists(path):
        os.unlink(path)
    return {"document_id": document_id, "status": "done", "chunk_count": len(chunks)}
