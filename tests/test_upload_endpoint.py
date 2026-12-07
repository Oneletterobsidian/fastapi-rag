"""
test_upload_endpoint.py

测试上传、状态查询、重试三个接口（第 2 天第 3 步改造后的版本）。

- 不启动 Celery worker、不连 Redis：用 monkeypatch 替换 process_document_task.delay，
  只验证接口有没有把正确的 document_id 投递出去。
- SHARED_UPLOAD_DIR 指向 pytest 的临时目录。
- 文档状态以数据库为准，所以这里直接查测试库验证。
"""

import hashlib
import io
from unittest.mock import MagicMock

import pytest

import main
from database import SessionLocal
from document_store import stored_path
from models import Document


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("SHARED_UPLOAD_DIR", str(tmp_path))
    delay = MagicMock(return_value=MagicMock(id="task-1"))
    monkeypatch.setattr(main.process_document_task, "delay", delay)
    yield delay
    with SessionLocal() as db:
        db.query(Document).delete()
        db.commit()


def _upload(client, content: bytes, filename="a.txt", **form):
    return client.post(
        "/documents/upload",
        files={"file": (filename, io.BytesIO(content), "text/plain")},
        data=form,
    )


def _doc(document_id):
    with SessionLocal() as db:
        return db.get(Document, document_id)


# ---------- 校验 ----------

def test_rejects_unsupported_format(client, _isolated):
    resp = _upload(client, b"x", filename="note.md")
    assert resp.status_code == 400
    assert "只支持" in resp.json()["detail"]
    _isolated.assert_not_called()


def test_rejects_unknown_doc_type(client):
    resp = _upload(client, b"x", doc_type="random")
    assert resp.status_code == 400


def test_rejects_empty_file(client, tmp_path):
    resp = _upload(client, b"")
    assert resp.status_code == 400
    assert list(tmp_path.iterdir()) == []


def test_rejects_file_over_size_limit(client, tmp_path, monkeypatch, _isolated):
    """D24：超过上限返回 413，并且不留下半截临时文件"""
    monkeypatch.setenv("MAX_UPLOAD_MB", "1")
    resp = _upload(client, b"x" * (1024 * 1024 + 1))
    assert resp.status_code == 413
    assert list(tmp_path.iterdir()) == []
    _isolated.assert_not_called()


# ---------- 正常上传 ----------

def test_upload_creates_pending_document_and_dispatches(client, tmp_path, _isolated):
    content = "权利要求1. 一种电池。".encode("utf-8")
    resp = _upload(client, content, filename="CN1.txt", publication_number="CN112345678A")

    assert resp.status_code == 202
    data = resp.json()
    assert data["status"] == "pending"
    assert data["duplicate"] is False
    assert data["publication_number"] == "CN112345678A"

    doc = _doc(data["document_id"])
    assert doc.content_sha256 == hashlib.sha256(content).hexdigest()
    _isolated.assert_called_once_with(data["document_id"])

    # 文件按内容哈希命名保存，没有残留的临时文件
    assert [p.name for p in tmp_path.iterdir()] == [f"{doc.content_sha256}.txt"]


def test_duplicate_upload_returns_existing_document(client, tmp_path, _isolated):
    """D19：同一份内容上传两次，只入库、只处理一次"""
    first = _upload(client, b"same bytes", filename="a.txt").json()
    second = _upload(client, b"same bytes", filename="renamed.txt")

    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    assert second.json()["document_id"] == first["document_id"]
    _isolated.assert_called_once()
    assert len(list(tmp_path.iterdir())) == 1


def test_same_publication_number_different_content_conflicts(client):
    _upload(client, b"version 1", publication_number="CN112345678A")
    resp = _upload(client, b"version 2", publication_number="CN112345678A")
    assert resp.status_code == 409


def test_queue_unavailable_marks_document_failed(client, _isolated):
    """投递失败时不能让文档永远停在 pending"""
    _isolated.side_effect = ConnectionError("redis down")
    resp = _upload(client, b"content")
    assert resp.status_code == 503

    with SessionLocal() as db:
        doc = db.query(Document).one()
    assert doc.status == "failed"
    assert "任务队列不可用" in doc.error_message


# ---------- 状态查询 ----------

def test_get_unknown_document_returns_404(client):
    """D23：原来查不存在的 task_id 也返回 PENDING"""
    assert client.get("/documents/999999").status_code == 404


def test_get_document_returns_database_status(client):
    document_id = _upload(client, b"content").json()["document_id"]
    resp = client.get(f"/documents/{document_id}")
    assert resp.status_code == 200
    assert resp.json()["status"] == "pending"


# ---------- 重试 ----------

def _mark_failed(document_id):
    with SessionLocal() as db:
        doc = db.get(Document, document_id)
        doc.status = "failed"
        doc.error_message = "boom"
        db.commit()


def test_retry_failed_document_redispatches(client, _isolated):
    """D21：失败时文件被保留，所以可以重跑"""
    document_id = _upload(client, b"content").json()["document_id"]
    _mark_failed(document_id)

    resp = client.post(f"/documents/{document_id}/retry")
    assert resp.status_code == 202
    assert resp.json()["status"] == "pending"
    assert resp.json()["error_message"] is None
    assert _isolated.call_count == 2


def test_retry_rejects_document_that_is_not_failed(client):
    document_id = _upload(client, b"content").json()["document_id"]
    assert client.post(f"/documents/{document_id}/retry").status_code == 409


def test_retry_rejects_when_file_is_gone(client):
    document_id = _upload(client, b"content", filename="a.txt").json()["document_id"]
    _mark_failed(document_id)
    doc = _doc(document_id)
    stored = stored_path(doc.content_sha256, doc.original_filename)
    import os
    os.remove(stored)

    resp = client.post(f"/documents/{document_id}/retry")
    assert resp.status_code == 409
    assert "重新上传" in resp.json()["detail"]
