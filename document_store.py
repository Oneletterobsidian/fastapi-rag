"""
document_store.py

API 和 worker 共用的文档存储约定。

上传的文件按内容哈希命名（内容寻址）：同一份内容永远对应同一个路径，
所以重复上传不会产生多份文件，任务重跑时也总能找到它。
"""

import os

ALLOWED_SUFFIXES = (".txt", ".pdf", ".docx")


def upload_dir() -> str:
    # api 和 worker 两个容器都挂载了同一个卷；本地测试用环境变量指向临时目录
    return os.getenv("SHARED_UPLOAD_DIR", "/app/shared_uploads")


def file_suffix(filename: str) -> str:
    return os.path.splitext(filename or "")[1].lower()


def stored_path(content_sha256: str, original_filename: str) -> str:
    return os.path.join(upload_dir(), f"{content_sha256}{file_suffix(original_filename)}")
