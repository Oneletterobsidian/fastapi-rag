"""
test_tasks.py

测试文档处理任务本身（用 .run() 直接执行任务函数，不经过 Redis 和 worker）。
embedding 模型和 Chroma 集合是 conftest.py 里的假对象；文档状态写在测试用的 SQLite 里。

重点验证第 1 天的 D18（空文档）、D21（失败后能重跑）、D22（重复执行要幂等）。
"""

from datetime import datetime, timedelta, timezone

import pytest

import tasks as tasks_module
from database import SessionLocal
from document_store import stored_path
from models import Document
from tasks import process_document_task


@pytest.fixture(autouse=True)
def _upload_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARED_UPLOAD_DIR", str(tmp_path))
    tasks_module.embed_model.encode.return_value.tolist.return_value = [[0.1]] * 10
    yield
    with SessionLocal() as db:
        db.query(Document).delete()
        db.commit()


def _make_document(text: str, status="pending", sha="a" * 64, **fields):
    with SessionLocal() as db:
        doc = Document(
            doc_type="patent", content_sha256=sha, original_filename="CN1.txt",
            status=status, **fields,
        )
        db.add(doc)
        db.commit()
        path = stored_path(doc.content_sha256, doc.original_filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return doc.id, path


def _doc(document_id):
    with SessionLocal() as db:
        return db.get(Document, document_id)


def test_success_marks_done_and_deletes_file():
    document_id, path = _make_document("权利要求1. 一种电池。" * 30)

    result = process_document_task.run(document_id)

    doc = _doc(document_id)
    assert doc.status == "done"
    assert doc.chunk_count == result["chunk_count"] >= 1
    assert doc.error_message is None
    tasks_module.collection.add.assert_called_once()
    import os
    assert not os.path.exists(path)


def test_writes_are_idempotent_delete_then_add_with_deterministic_ids():
    """D22：先按 document_id 删旧向量，再用由文档 id 派生的 id 写入"""
    document_id, _ = _make_document("测试内容" * 100)

    process_document_task.run(document_id)

    tasks_module.collection.delete.assert_called_once_with(where={"document_id": document_id})
    kwargs = tasks_module.collection.add.call_args.kwargs
    assert kwargs["ids"] == [f"doc{document_id}_{i}" for i in range(len(kwargs["ids"]))]
    assert all(m["document_id"] == document_id for m in kwargs["metadatas"])


def test_second_run_on_done_document_is_skipped():
    """消息被重复投递时，已完成的文档不会再处理一遍"""
    document_id, _ = _make_document("内容")
    process_document_task.run(document_id)

    result = process_document_task.run(document_id)

    assert result["skipped"] is True
    tasks_module.collection.add.assert_called_once()


def test_fresh_processing_document_is_not_claimed_twice():
    """另一个 worker 刚抢占、还在处理中：不能再抢"""
    document_id, _ = _make_document("内容", status="processing")
    assert process_document_task.run(document_id)["skipped"] is True
    tasks_module.collection.add.assert_not_called()


def test_stale_processing_document_is_reclaimed():
    """上一个 worker 抢占后死掉了：超过 STALE_AFTER 允许重新处理"""
    document_id, _ = _make_document("内容", status="processing")
    with SessionLocal() as db:
        doc = db.get(Document, document_id)
        doc.updated_at = datetime.now(timezone.utc) - tasks_module.STALE_AFTER - timedelta(minutes=1)
        db.commit()

    process_document_task.run(document_id)

    assert _doc(document_id).status == "done"


def test_empty_text_marks_failed_without_embedding():
    """D18：扫描件提取不出文字，标记失败并说明原因，不去调用 embedding 和 Chroma"""
    document_id, _ = _make_document("   \n  ")

    process_document_task.run(document_id)

    doc = _doc(document_id)
    assert doc.status == "failed"
    assert "未提取到文字" in doc.error_message
    tasks_module.embed_model.encode.assert_not_called()
    tasks_module.collection.add.assert_not_called()


def test_failure_marks_failed_and_keeps_file_for_retry():
    """D21：原来失败时也会删文件，导致无法重跑；现在失败时保留文件"""
    document_id, path = _make_document("内容")
    tasks_module.collection.add.side_effect = RuntimeError("模拟Chroma写入失败")

    with pytest.raises(RuntimeError):
        process_document_task.run(document_id)

    doc = _doc(document_id)
    assert doc.status == "failed"
    assert "模拟Chroma写入失败" in doc.error_message
    import os
    assert os.path.exists(path)


def test_missing_document_is_skipped():
    assert process_document_task.run(424242)["skipped"] is True


def test_celery_reliability_settings():
    conf = tasks_module.celery_app.conf
    assert conf.task_acks_late is True
    assert conf.task_reject_on_worker_lost is True
    assert conf.worker_prefetch_multiplier == 1
