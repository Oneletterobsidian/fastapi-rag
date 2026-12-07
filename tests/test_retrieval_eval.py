"""
test_retrieval_eval.py

测试检索评估框架本身：指标算得对不对、覆盖判断对不对、标注检查能不能发现错误。
用一个确定性的「字符二元组哈希」假 embedding，不加载真实模型；它只用来验证流程，
不代表任何检索效果。
"""

import hashlib
from pathlib import Path

import numpy as np
import pytest

from doc_utils import split_text, split_text_spans
from evaluation.retrieval_eval import (
    build_chunks,
    covers,
    evaluate,
    load_eval_set,
    score_ranking,
    validate,
)
from patent_chunker import locate_units

SAMPLE_SET = Path(__file__).resolve().parent.parent / "evaluation" / "sample" / "eval_set.json"
PUB = "CN000000001A"


class ToyEmbedder:
    """字符二元组哈希到 256 维再归一化：相同的字越多，向量越接近。"""

    def encode(self, texts, normalize_embeddings=True):
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for i, t in enumerate(texts):
            for a, b in zip(t, t[1:]):
                out[i, int(hashlib.md5((a + b).encode()).hexdigest(), 16) % 256] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


@pytest.fixture(scope="module")
def sample():
    return load_eval_set(SAMPLE_SET)


# ---------------- 指标 ----------------

def test_score_ranking_metrics():
    a, b, c = (PUB, "para", 1), (PUB, "para", 2), (PUB, "para", 3)
    ranked = [frozenset(), frozenset({a}), frozenset({a, b}), frozenset(), frozenset({c})]
    s = score_ranking(ranked, {a, b, c}, ks=(1, 3, 5))
    assert s["hit@1"] == 0 and s["recall@1"] == 0
    assert s["hit@3"] == 1 and s["recall@3"] == pytest.approx(2 / 3)
    assert s["recall@5"] == 1
    assert s["mrr"] == pytest.approx(1 / 2)
    assert s["first_relevant_rank"] == 2
    assert s["precision@3"] == pytest.approx(2 / 3)
    assert s["precision@5"] == pytest.approx(3 / 5)


def test_precision_and_context_length_penalize_big_chunks():
    """只看 Hit 会偏向大块：一个覆盖很多单元的大块，命中容易，但上下文成本高"""
    rel = (PUB, "para", 1)
    big = score_ranking([frozenset({rel, (PUB, "para", 2), (PUB, "para", 3)})], {rel}, ks=(1,),
                        chunk_lengths=[900])
    small = score_ranking([frozenset({rel})], {rel}, ks=(1,), chunk_lengths=[150])
    assert big["hit@1"] == small["hit@1"] == 1
    assert big["context_chars@1"] > small["context_chars@1"]


def test_score_ranking_when_nothing_found():
    s = score_ranking([frozenset()] * 3, {(PUB, "para", 9)}, ks=(1, 3))
    assert s["hit@3"] == 0 and s["mrr"] == 0 and s["first_relevant_rank"] is None


# ---------------- 覆盖判断 ----------------

@pytest.mark.parametrize("chunk,unit,expected", [
    ((0, 300), (100, 200), True),     # 段落完全在块里
    ((0, 300), (250, 1000), False),   # 只重叠 50 字：不到段落的一半，也不到块的一半
    ((0, 300), (100, 1000), True),    # 重叠 200 字：超过块的一半（长段落的情况）
    ((0, 300), (300, 400), False),    # 不重叠
])
def test_fixed_chunk_coverage_rule(chunk, unit, expected):
    assert covers(chunk, unit) is expected


def test_split_text_spans_matches_split_text():
    text = "".join(chr(0x4E00 + i % 300) for i in range(777))
    assert [text[s:e] for s, e in split_text_spans(len(text))] == split_text(text)


def test_locate_units_on_sample(sample):
    corpus, _ = sample
    text = corpus[0]["text"]
    units = locate_units(text)
    assert {n for k, n in units if k == "claim"} == {1, 2, 3, 4}
    assert {n for k, n in units if k == "para"} == set(range(1, 9))
    s, e = units[("para", 3)]
    assert text[s:e].startswith("[0003]")
    s, e = units[("claim", 2)]
    assert text[s:e].lstrip().startswith("2.")


def test_both_strategies_assign_units_to_chunks(sample):
    corpus, _ = sample
    text = corpus[0]["text"]
    structural = build_chunks("structural", PUB, text)
    fixed = build_chunks("fixed", PUB, text)
    assert all(c.units for c in structural)
    # 每个段落、每条权利要求至少被一个块覆盖（否则这个证据在该策略下永远找不到）
    for chunks in (structural, fixed):
        covered = set().union(*(c.units for c in chunks))
        assert {(PUB, "para", n) for n in range(1, 9)} <= covered


# ---------------- 标注检查 ----------------

def test_sample_eval_set_is_valid(sample):
    corpus, items = sample
    assert validate(corpus, items) == []


def test_validate_catches_annotation_mistakes(sample):
    corpus, items = sample
    bad = [
        {"id": "X-1", "query": "q", "evidence": [{"publication_number": PUB, "paragraphs": [99]}]},
        {"id": "X-2", "query": "q", "evidence": [{"publication_number": "CN404A", "claims": [1]}]},
        {"id": "X-2", "query": "q", "evidence": []},
    ]
    problems = validate(corpus, bad)
    assert any("找不到 段落 99" in p for p in problems)
    assert any("没有 CN404A" in p for p in problems)
    assert any("id 重复" in p for p in problems)
    assert any("没有证据" in p for p in problems)


# ---------------- 端到端（假 embedding） ----------------

def test_evaluate_end_to_end_report_shape(sample):
    corpus, items = sample
    report = evaluate(corpus, items, ToyEmbedder(), ks=(1, 3))
    assert set(report["strategies"]) == {"fixed", "structural"}
    for s in report["strategies"].values():
        o = s["overall"]
        assert o["n"] == len(items)
        assert 0 <= o["recall@3"] <= 1 and 0 <= o["mrr"] <= 1
        assert set(s["by_scenario"]) == {"A", "B"}
        assert all(len(r["top"]) <= 3 for r in s["items"])


def test_filter_restricts_search_to_one_document(sample):
    corpus, items = sample
    b_items = [it for it in items if it.get("filter_publication_number")]
    report = evaluate(corpus, b_items, ToyEmbedder(), ks=(3,))
    for s in report["strategies"].values():
        for row, item in zip(s["items"], b_items):
            assert all(t["label"].startswith(item["filter_publication_number"]) or t["label"] == "（无单元）"
                       for t in row["top"])


# ---------------- 文献级 ----------------

def _fake_index(rows):
    """rows: [(公开号, 向量)]，直接构造索引，不经过切分和 embedding。"""
    from evaluation.retrieval_eval import IndexedChunk, StrategyIndex
    idx = StrategyIndex("fake", {})
    idx.chunks = [IndexedChunk(pub, "t", frozenset(), pub) for pub, _ in rows]
    idx.vectors = np.asarray([v for _, v in rows], dtype=np.float32)
    return idx


def test_rank_documents_max_pools_chunks_merges_a_b_and_excludes_query():
    from evaluation.retrieval_eval import rank_documents
    idx = _fake_index([
        ("CN100000001B", [1.0, 0.0]),     # 查询专利自己：必须被排除
        ("CN100000010A", [0.6, 0.8]),
        ("CN100000010B", [0.9, 0.436]),   # 同一件申请的 B 版：和 A 版合并，取更近的一块
        ("CN100000020A", [0.8, 0.6]),
        ("CN100000020A", [0.0, 1.0]),     # 同一篇的另一块，更远，不影响排名
    ])
    ranked = rank_documents(idx, np.array([1.0, 0.0], dtype=np.float32), exclude_roots=["CN100000001"])
    assert [r for r, _ in ranked] == ["CN100000010", "CN100000020"]
    assert ranked[0][1] == pytest.approx(0.1, abs=1e-3)


def test_document_level_items_are_scored_separately(sample):
    corpus, items = sample
    doc_items = [{
        "id": "D-001", "scenario": "B-doc", "level": "document",
        "query": "一种锂电池隔膜，包括聚乙烯基膜，表面涂覆氧化铝陶瓷涂层",
        "exclude_roots": [],
        "evidence": [{"publication_number": "CN000000002A"}],
    }]
    assert validate(corpus, doc_items) == []
    report = evaluate(corpus, items + doc_items, ToyEmbedder(), ks=(1, 3))
    for s in report["strategies"].values():
        assert s["overall"]["n"] == len(items)                 # 段落级不受影响
        d = s["document_level"]["overall"]
        assert d["n"] == 1 and d["hit@3"] == "1/1"            # 语料只有 2 篇，前 3 一定包含
        assert "avg_context_chars@1" not in d


def test_validate_document_level_evidence_must_exist(sample):
    corpus, _ = sample
    bad = [{"id": "D-9", "query": "q", "level": "document", "evidence": [{"publication_number": "CN404A"}]}]
    assert any("没有 CN404A" in p for p in validate(corpus, bad))


def test_experiment_runner_builds_comparison_table():
    from evaluation.run_experiments import run
    md, full = run([SAMPLE_SET], ToyEmbedder())
    table_rows = [l for l in md.splitlines() if l.startswith("| 段落级")]
    assert len(table_rows) == 4                      # 2 种切分 × 2 种查询前缀
    assert "条件" in md and "合成样例" in md          # 表头带测试条件
    assert set(full["results"][str(SAMPLE_SET)]) == {"instruction", "no_instruction"}
