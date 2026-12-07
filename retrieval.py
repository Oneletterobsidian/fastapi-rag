"""
retrieval.py

向量检索：编码问题 → 查 Chroma → 按距离阈值过滤 → 整理出处。

都是同步的阻塞调用（embedding 是 CPU 计算，Chroma 是 HTTP 请求），
/chat 里用 asyncio.to_thread 放进线程池执行，不卡住事件循环（D8）。
"""

import os
from dataclasses import dataclass

from rag_core import QUERY_INSTRUCTION, collection, embed_model


@dataclass
class Hit:
    text: str
    metadata: dict
    distance: float

    @property
    def label(self) -> str:
        """给人看的出处，例如「CN112345678A 权利要求1」「CN112345678A [0035]-[0037]」。"""
        m = self.metadata
        doc = m.get("publication_number") or m.get("source", "未知文档")
        if m.get("claim_no"):
            return f"{doc} 权利要求{m['claim_no']}"
        if m.get("para_start"):
            start, end = m["para_start"], m.get("para_end", m["para_start"])
            return f"{doc} [{start:04d}]" if start == end else f"{doc} [{start:04d}]-[{end:04d}]"
        return doc

    def citation(self) -> dict:
        keys = ("document_id", "source", "publication_number", "section",
                "claim_no", "para_start", "para_end")
        return {
            "label": self.label,
            "distance": round(self.distance, 4),
            **{k: self.metadata[k] for k in keys if k in self.metadata},
        }


def top_k() -> int:
    return int(os.getenv("RAG_TOP_K", "3"))


def max_distance() -> float:
    # 0.5 沿用原来的经验值，第 3 天用评估集校准（D15）
    return float(os.getenv("RAG_MAX_DISTANCE", "0.5"))


def retrieve(question: str) -> list[Hit]:
    """返回按距离从近到远排序、且通过阈值的结果。空库时返回空列表（不再先调用 count()）。"""
    query_vec = embed_model.encode(QUERY_INSTRUCTION + question, normalize_embeddings=True).tolist()
    results = collection.query(
        query_embeddings=[query_vec],
        n_results=top_k(),
        include=["documents", "metadatas", "distances"],
    )
    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []
    dists = results["distances"][0] if results["distances"] else []
    limit = max_distance()
    hits = [Hit(t, m or {}, d) for t, m, d in zip(docs, metas, dists) if d < limit]
    return sorted(hits, key=lambda h: h.distance)


def ordered_sources(hits: list[Hit]) -> list[str]:
    """去重但保持相关度顺序（原来用 set()，顺序是随机的，D16）。"""
    return list(dict.fromkeys(h.metadata.get("source", "") for h in hits if h.metadata.get("source")))
