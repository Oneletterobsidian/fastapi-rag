"""
upload_test_docs.py

自动把评估用的参考文档上传进知识库，避免每次手动在Swagger页面点来点去。

运行前提：docker compose up 已经把系统跑起来了（api/worker/redis/chroma四个容器）。

因为文档处理是异步的（Celery后台任务），这里会等待每个文档真正处理完成
（轮询 /documents/status/{task_id}），确认写入向量库成功之后，再上传下一个，
避免"以为传完了但其实还在后台跑"的情况。
"""

import time
import requests

API_BASE_URL = "http://localhost:8000"

TEST_DOCS = [
    "eval_docs/company_overview.txt",
    "eval_docs/support_policy.txt",
    "eval_docs/product_spec.txt",
]


def upload_and_wait(file_path: str, timeout: int = 60):
    """上传一个文件，并轮询状态接口直到处理完成（或超时）"""
    with open(file_path, "rb") as f:
        resp = requests.post(
            f"{API_BASE_URL}/documents/upload",
            files={"file": (file_path.split("/")[-1], f, "text/plain")},
        )
    resp.raise_for_status()
    document_id = resp.json()["document_id"]
    if resp.json().get("duplicate"):
        print(f"已存在：{file_path}（document_id={document_id}，状态 {resp.json()['status']}）")
        return
    print(f"已提交：{file_path}（document_id={document_id}），等待后台处理...")

    start = time.time()
    while time.time() - start < timeout:
        doc = requests.get(f"{API_BASE_URL}/documents/{document_id}").json()

        if doc["status"] == "done":
            print(f"  处理完成：切成了 {doc['chunk_count']} 块")
            return
        elif doc["status"] == "failed":
            print(f"  处理失败：{doc.get('error_message')}")
            return

        time.sleep(2)

    print(f"  超时：{timeout}秒内没有确认完成，请手动检查 /documents/{document_id}")


if __name__ == "__main__":
    for doc_path in TEST_DOCS:
        upload_and_wait(doc_path)
    print("\n全部测试文档上传完成！")
