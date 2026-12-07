"""
evaluation/retrieval_eval.py

检索层评估：不调用大模型，只看「该找到的证据有没有被找到、排第几」。

为什么单独评估检索层：第 1 天发现端到端评估会掩盖检索失败（D37）。大模型裁判只看最终答案，
检索为空、模型靠通用知识编出来的答案也能被判对。

核心设计：
1. **证据按原文位置标注**：「公开号 + 段落号」或「公开号 + 权利要求号」，不按 chunk id 标注，
   所以同一套标注可以比较任意切分方式。
2. **块覆盖了哪些证据单元**：
   - 结构化切分的块：直接读元数据（claim_no、para_start..para_end）。
   - 固定长度切分的块：没有元数据，用它在原文中的位置 [start, end) 和每个段落的位置比对。
     覆盖规则：重叠字符数 ≥ min(单元长度的一半, 块长度的一半)。
     即「包含了这个段落的一半以上」，或者「这个块一半以上的内容来自这个段落」。
3. **指标**（k 取 1、3、5、10）：
   - Recall@k：前 k 个块覆盖的证据单元 / 全部证据单元，再对题目取平均
   - Hit@k：前 k 个块里至少覆盖一个证据单元的题目占比
   - MRR：第一个覆盖证据的块排第几，取倒数（前 k_max 个都没有记 0）
4. **检索用精确的余弦相似度**（向量已归一化，内积 = 余弦），不经过 Chroma，结果确定、可复现。
   线上用的是 HNSW 近似检索，小语料下两者结果基本一致。

用法：
    python -m evaluation.retrieval_eval --eval-set evaluation/sample/eval_set.json
    python -m evaluation.retrieval_eval --eval-set ... --strategies fixed,structural --no-query-instruction
"""

import argparse
import json
import statistics
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from doc_utils import parse_document, split_text_spans
from embedding_config import EMBED_MODEL_NAME, QUERY_INSTRUCTION
from evaluation.build_dataset import root_of
from patent_chunker import DEFAULT_MAX_CHARS, chunk_patent, locate_units

DEFAULT_KS = (1, 3, 5, 10)
FIXED_SIZE, FIXED_OVERLAP = 300, 50

# 证据单元：(公开号, "para" / "claim", 编号)
Unit = tuple[str, str, int]


@dataclass
class IndexedChunk:
    publication_number: str
    text: str
    units: frozenset          # 覆盖的证据单元
    label: str


@dataclass
class StrategyIndex:
    name: str
    params: dict
    chunks: list[IndexedChunk] = field(default_factory=list)
    vectors: np.ndarray | None = None


# ---------------- 覆盖判断 ----------------

def covers(chunk_span: tuple[int, int], unit_span: tuple[int, int]) -> bool:
    """固定长度块是否覆盖某个单元：重叠 ≥ min(单元长度的一半, 块长度的一半)。"""
    overlap = min(chunk_span[1], unit_span[1]) - max(chunk_span[0], unit_span[0])
    if overlap <= 0:
        return False
    need = min((unit_span[1] - unit_span[0]) / 2, (chunk_span[1] - chunk_span[0]) / 2)
    return overlap >= need


def _structural_units(pub: str, meta: dict) -> frozenset:
    if "claim_no" in meta:
        return frozenset({(pub, "claim", meta["claim_no"])})
    if "para_start" in meta:
        return frozenset((pub, "para", n) for n in range(meta["para_start"], meta["para_end"] + 1))
    return frozenset()


def _label(units: frozenset) -> str:
    if not units:
        return "（无单元）"
    parts = sorted(units, key=lambda u: (u[1], u[2]))
    return f"{parts[0][0]} " + ",".join(f"{'权' if k == 'claim' else '¶'}{n}" for _, k, n in parts)


# ---------------- 建索引 ----------------

def build_chunks(strategy: str, pub: str, text: str) -> list[IndexedChunk]:
    if strategy == "structural":
        out = []
        for c in chunk_patent(text, max_chars=DEFAULT_MAX_CHARS):
            units = _structural_units(pub, c.metadata)
            if c.metadata.get("strategy") == "fixed":
                # 识别不出结构、退回了固定长度：没有元数据，覆盖关系无法判断
                units = frozenset()
            out.append(IndexedChunk(pub, c.text, units, _label(units)))
        return out
    if strategy == "fixed":
        unit_spans = locate_units(text)
        out = []
        for s, e in split_text_spans(len(text), FIXED_SIZE, FIXED_OVERLAP):
            units = frozenset((pub, k, n) for (k, n), span in unit_spans.items() if covers((s, e), span))
            out.append(IndexedChunk(pub, text[s:e], units, _label(units)))
        return out
    raise ValueError(f"未知的切分策略：{strategy}")


STRATEGY_PARAMS = {
    "fixed": {"chunk_size": FIXED_SIZE, "overlap": FIXED_OVERLAP},
    "structural": {"max_chars": DEFAULT_MAX_CHARS},
}


def build_index(strategy: str, corpus: list[dict], embedder) -> StrategyIndex:
    index = StrategyIndex(strategy, STRATEGY_PARAMS[strategy])
    for doc in corpus:
        index.chunks.extend(build_chunks(strategy, doc["publication_number"], doc["text"]))
    texts = [c.text for c in index.chunks]
    index.vectors = np.asarray(embedder.encode(texts, normalize_embeddings=True), dtype=np.float32)
    return index


# ---------------- 检索与打分 ----------------

def search(index: StrategyIndex, query_vec: np.ndarray, k: int, only_pub: str | None = None):
    """返回 [(块下标, 余弦距离)]，按距离从近到远。"""
    candidates = np.arange(len(index.chunks))
    if only_pub:
        candidates = np.array([i for i in candidates if index.chunks[i].publication_number == only_pub])
    if len(candidates) == 0:
        return []
    sims = index.vectors[candidates] @ query_vec
    order = np.argsort(-sims)[:k]
    return [(int(candidates[i]), float(1 - sims[i])) for i in order]


def rank_documents(index: StrategyIndex, query_vec: np.ndarray, exclude_roots=()) -> list[tuple[str, float]]:
    """文献级排序：每篇文献取它最相似的那一块作为文献得分（max-pooling），按距离从近到远。

    同一件申请的 A、B 版按 root 合并成一篇。exclude_roots 用来排除查询专利自己。
    """
    sims = index.vectors @ query_vec
    exclude = set(exclude_roots)
    ranked, seen = [], set()
    for i in np.argsort(-sims):
        root = root_of(index.chunks[i].publication_number)
        if root in exclude or root in seen:
            continue
        seen.add(root)
        ranked.append((root, float(1 - sims[i])))
    return ranked


def score_ranking(ranked_units: list[frozenset], relevant: set, ks=DEFAULT_KS,
                  chunk_lengths: list[int] | None = None) -> dict:
    """纯函数：给定前若干个块各自覆盖的单元，算 Recall@k、Hit@k、Precision@k、MRR。

    只看 Recall / Hit 会偏向大块：一个块覆盖的单元越多，越容易「命中」。
    所以同时算 Precision@k（前 k 块里相关块的比例）和 context_chars@k（前 k 块的总字数，
    也就是塞给大模型的上下文长度），比较切分方式时要几个指标一起看。
    """
    result = {}
    for k in ks:
        top = ranked_units[:k]
        covered = set().union(*top) & relevant if top else set()
        result[f"recall@{k}"] = len(covered) / len(relevant)
        result[f"hit@{k}"] = 1.0 if covered else 0.0
        result[f"precision@{k}"] = sum(1 for u in top if u & relevant) / k
        if chunk_lengths is not None:
            result[f"context_chars@{k}"] = sum(chunk_lengths[:k])
    first = next((r for r, u in enumerate(ranked_units[: max(ks)], start=1) if u & relevant), None)
    result["mrr"] = 1.0 / first if first else 0.0
    result["first_relevant_rank"] = first
    return result


def evidence_units(item: dict) -> set:
    units = set()
    for ev in item["evidence"]:
        pub = ev["publication_number"]
        units.update((pub, "para", n) for n in ev.get("paragraphs", []))
        units.update((pub, "claim", n) for n in ev.get("claims", []))
    return units


# ---------------- 评估集 ----------------

def load_eval_set(path: Path) -> tuple[list[dict], list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    corpus = []
    for doc in data["corpus"]:
        text = parse_document(str((path.parent / doc["path"]).resolve()))
        corpus.append({**doc, "text": text})
    return corpus, data["items"]


def validate(corpus: list[dict], items: list[dict]) -> list[str]:
    """检查标注：证据里的公开号、段落号、权利要求号在原文里是否真的存在。标注错误会直接污染指标。"""
    located = {d["publication_number"]: locate_units(d["text"]) for d in corpus}
    problems = []
    seen_ids = set()
    for item in items:
        if item["id"] in seen_ids:
            problems.append(f"{item['id']}：id 重复")
        seen_ids.add(item["id"])
        if not item.get("evidence"):
            problems.append(f"{item['id']}：没有证据")
        for pub, kind, n in sorted(evidence_units(item)):
            if pub not in located:
                problems.append(f"{item['id']}：语料里没有 {pub}")
            elif (kind, n) not in located[pub]:
                problems.append(f"{item['id']}：{pub} 里找不到 {'权利要求' if kind == 'claim' else '段落'} {n}")
        flt = item.get("filter_publication_number")
        if flt and flt not in located:
            problems.append(f"{item['id']}：过滤条件里的 {flt} 不在语料里")
        if item.get("level") == "document":
            for ev in item.get("evidence", []):
                if ev["publication_number"] not in located:
                    problems.append(f"{item['id']}：语料里没有 {ev['publication_number']}")
    return problems


# ---------------- 汇总 ----------------

def _summary(rows: list[dict], ks) -> dict:
    n = len(rows)
    out = {"n": n}
    for k in ks:
        hits = sum(r["scores"][f"hit@{k}"] for r in rows)
        out[f"hit@{k}"] = f"{int(hits)}/{n}"
        out[f"hit_rate@{k}"] = round(hits / n, 4) if n else None
        out[f"recall@{k}"] = round(statistics.fmean(r["scores"][f"recall@{k}"] for r in rows), 4) if n else None
        out[f"precision@{k}"] = round(statistics.fmean(r["scores"][f"precision@{k}"] for r in rows), 4) if n else None
        if n and all(f"context_chars@{k}" in r["scores"] for r in rows):
            out[f"avg_context_chars@{k}"] = round(statistics.fmean(r["scores"][f"context_chars@{k}"] for r in rows), 1)
    out["mrr"] = round(statistics.fmean(r["scores"]["mrr"] for r in rows), 4) if n else None
    # 阈值校准用：最近的相关块距离 vs 排在最前的无关块距离
    rel = [r["best_relevant_distance"] for r in rows if r["best_relevant_distance"] is not None]
    irr = [r["best_irrelevant_distance"] for r in rows if r["best_irrelevant_distance"] is not None]
    out["distance"] = {
        "best_relevant": _quantiles(rel),
        "best_irrelevant": _quantiles(irr),
    }
    return out


def _quantiles(values: list[float]) -> dict | None:
    if not values:
        return None
    v = sorted(values)
    pick = lambda q: round(v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))], 4)  # noqa: E731
    return {"n": len(v), "min": round(v[0], 4), "p50": pick(0.5), "max": round(v[-1], 4)}


def evaluate(corpus, items, embedder, strategies=("fixed", "structural"), ks=DEFAULT_KS,
             use_query_instruction=True) -> dict:
    k_max = max(ks)
    report = {"strategies": {}}
    queries = [(QUERY_INSTRUCTION if use_query_instruction else "") + it["query"] for it in items]
    query_vecs = np.asarray(embedder.encode(queries, normalize_embeddings=True), dtype=np.float32)

    for strategy in strategies:
        index = build_index(strategy, corpus, embedder)
        rows, doc_rows = [], []
        for item, qv in zip(items, query_vecs):
            if item.get("level") == "document":
                doc_rows.append(_document_row(index, item, qv, ks))
                continue
            relevant = evidence_units(item)
            # 多取一些，用来找「排在最前的无关块」的距离
            ranked = search(index, qv, k_max * 3, item.get("filter_publication_number"))
            ranked_units = [index.chunks[i].units for i, _ in ranked]
            rel_d = [d for (i, d) in ranked if index.chunks[i].units & relevant]
            irr_d = [d for (i, d) in ranked if not index.chunks[i].units & relevant]
            rows.append({
                "id": item["id"],
                "scenario": item.get("scenario"),
                "query": item["query"],
                "evidence": sorted(_label(frozenset({u})) for u in relevant),
                "scores": score_ranking(ranked_units[:k_max], relevant, ks,
                                        [len(index.chunks[i].text) for i, _ in ranked[:k_max]]),
                "best_relevant_distance": round(min(rel_d), 4) if rel_d else None,
                "best_irrelevant_distance": round(min(irr_d), 4) if irr_d else None,
                "top": [{"label": index.chunks[i].label, "distance": round(d, 4),
                         "relevant": bool(index.chunks[i].units & relevant)}
                        for i, d in ranked[:k_max]],
            })
        scenarios = sorted({r["scenario"] for r in rows if r["scenario"]})
        report["strategies"][strategy] = {
            "params": index.params,
            "chunk_count": len(index.chunks),
            "chunks_without_units": sum(1 for c in index.chunks if not c.units),
            "overall": _summary(rows, ks),
            "by_scenario": {s: _summary([r for r in rows if r["scenario"] == s], ks) for s in scenarios},
            "items": rows,
        }
        if doc_rows:
            report["strategies"][strategy]["document_level"] = {
                "overall": _summary(doc_rows, ks),
                "items": doc_rows,
            }
    return report


def _document_row(index: StrategyIndex, item: dict, qv: np.ndarray, ks) -> dict:
    """文献级的一道题：标准答案是若干篇文献（按 root），看它们在文献排序里排第几。"""
    k_max = max(ks)
    relevant = {root_of(e["publication_number"]) for e in item["evidence"]}
    ranked = rank_documents(index, qv, item.get("exclude_roots", ()))
    rel_d = [d for r, d in ranked if r in relevant]
    irr_d = [d for r, d in ranked if r not in relevant]
    return {
        "id": item["id"],
        "scenario": item.get("scenario"),
        "query_publication_number": item.get("query_publication_number"),
        "evidence": sorted(relevant),
        "scores": score_ranking([frozenset({r}) for r, _ in ranked[:k_max]], relevant, ks),
        "best_relevant_distance": round(min(rel_d), 4) if rel_d else None,
        "best_irrelevant_distance": round(min(irr_d), 4) if irr_d else None,
        "top": [{"doc": r, "distance": round(d, 4), "relevant": r in relevant} for r, d in ranked[:k_max]],
    }


def _git_state() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None
    return {"commit": run("rev-parse", "--short", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="检索层评估（Recall@k / Hit@k / MRR）")
    parser.add_argument("--eval-set", required=True, type=Path)
    parser.add_argument("--strategies", default="fixed,structural")
    parser.add_argument("--ks", default=",".join(map(str, DEFAULT_KS)))
    parser.add_argument("--no-query-instruction", action="store_true", help="查询不加 BGE 指令前缀（对照实验）")
    parser.add_argument("--out-dir", type=Path, default=Path("evaluation/results"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)

    corpus, items = load_eval_set(args.eval_set)
    problems = validate(corpus, items)
    if problems:
        print("标注有问题，先修正：", *problems, sep="\n  ")
        return 1
    print(f"标注检查通过：{len(corpus)} 篇文档，{len(items)} 道题")
    if args.validate_only:
        return 0

    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer(EMBED_MODEL_NAME)

    ks = tuple(int(k) for k in args.ks.split(","))
    strategies = tuple(args.strategies.split(","))
    report = evaluate(corpus, items, embedder, strategies, ks, not args.no_query_instruction)
    # 测试条件：每个数字都要说得清是在什么条件下测的
    report["conditions"] = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": _git_state(),
        "eval_set": str(args.eval_set),
        "eval_set_description": json.loads(args.eval_set.read_text(encoding="utf-8")).get("description"),
        "documents": len(corpus),
        "items": len(items),
        "embed_model": EMBED_MODEL_NAME,
        "query_instruction": not args.no_query_instruction,
        "search": "exact cosine (numpy), not Chroma HNSW",
        "coverage_rule": "structural: metadata; fixed: overlap >= min(unit_len/2, chunk_len/2)",
        "ks": list(ks),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = args.out_dir / f"retrieval-{args.eval_set.parent.name}-{stamp}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for name, s in report["strategies"].items():
        print(f"\n[{name}] {s['chunk_count']} 块")
        levels = [("段落级", s["overall"])] if s["overall"]["n"] else []
        if "document_level" in s:
            levels.append(("文献级", s["document_level"]["overall"]))
        for level_name, o in levels:
            print(f"  {level_name}（{o['n']} 题） MRR {o['mrr']:.3f}")
            for k in ks:
                ctx = f"  平均上下文 {o[f'avg_context_chars@{k}']:.0f} 字" if f"avg_context_chars@{k}" in o else ""
                print(f"    @{k}: Hit {o[f'hit@{k}']}  Recall {o[f'recall@{k}']:.3f}  "
                      f"Precision {o[f'precision@{k}']:.3f}{ctx}")
    print(f"\n详细结果：{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
