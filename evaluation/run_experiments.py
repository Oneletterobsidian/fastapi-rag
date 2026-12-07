"""
evaluation/run_experiments.py

一次跑完第 3 天的对比实验，输出一份汇总表（Markdown）+ 完整结果（JSON）。

实验组合：切分方式 {fixed, structural} × 查询前缀 {加 BGE 指令, 不加}。
embedding 模型只加载一次，语料按切分方式各建一次索引。

用法：
    python -m evaluation.run_experiments --eval-set data/eval_set_doc.json
    python -m evaluation.run_experiments --eval-set data/eval_set_doc.json --eval-set evaluation/sample/eval_set.json

结果写入 evaluation/results/experiments-<时间>.md / .json，表头附测试条件。
引用任何数字时，都要连同表头的测试条件一起说。
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from embedding_config import EMBED_MODEL_NAME
from evaluation.retrieval_eval import _git_state, evaluate, load_eval_set, validate

KS = (1, 3, 5, 10)


def _fmt(v, digits=3):
    return "—" if v is None else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))


def _rows_for(level_name: str, summary: dict, strategy: str, instruction: bool, chunk_count: int) -> str:
    ctx = summary.get("avg_context_chars@3")
    return (f"| {level_name} | {strategy} | {'加' if instruction else '不加'} | {chunk_count} | {summary['n']} | "
            f"{summary['hit@1']} | {summary['hit@3']} | {_fmt(summary.get('recall@3'))} | "
            f"{_fmt(summary.get('recall@5'))} | {_fmt(summary.get('recall@10'))} | "
            f"{_fmt(summary.get('precision@3'))} | {_fmt(summary.get('mrr'))} | "
            f"{'—' if ctx is None else f'{ctx:.0f}'} |")


def run(eval_sets: list[Path], embedder) -> tuple[str, dict]:
    git = _git_state()
    md = [f"# 检索对比实验（{datetime.now().strftime('%Y-%m-%d %H:%M')}）", ""]
    full = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git": git,
            "embed_model": EMBED_MODEL_NAME, "search": "exact cosine (numpy)", "results": {}}
    for path in eval_sets:
        corpus, items = load_eval_set(path)
        problems = validate(corpus, items)
        if problems:
            raise SystemExit(f"{path} 标注有问题：\n  " + "\n  ".join(problems))
        desc = json.loads(path.read_text(encoding="utf-8")).get("description", "")
        md += [f"## {path}", "",
               f"**条件**：{desc}；{len(corpus)} 篇文献、{len(items)} 道题；模型 `{EMBED_MODEL_NAME}`；"
               f"numpy 精确余弦检索；git `{git['commit']}`{'（有未提交改动）' if git['dirty'] else ''}。", "",
               "| 层级 | 切分 | 查询前缀 | 块数 | 题数 | Hit@1 | Hit@3 | Recall@3 | Recall@5 | Recall@10 | "
               "Precision@3 | MRR | 上下文@3（字） |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        full["results"][str(path)] = {}
        for instruction in (True, False):
            report = evaluate(corpus, items, embedder, ("fixed", "structural"), KS, instruction)
            full["results"][str(path)]["instruction" if instruction else "no_instruction"] = report
            for strategy, s in report["strategies"].items():
                if s["overall"]["n"]:
                    md.append(_rows_for("段落级", s["overall"], strategy, instruction, s["chunk_count"]))
                if "document_level" in s:
                    md.append(_rows_for("文献级", s["document_level"]["overall"], strategy, instruction, s["chunk_count"]))
        # 阈值校准参考：结构化切分、加前缀时，相关 / 无关结果的距离分布
        ref = full["results"][str(path)]["instruction"]["strategies"]["structural"]
        md += ["", "**距离分布（结构化切分、加前缀）**：用于校准线上阈值 0.5。", ""]
        for level_name, o in (("段落级", ref["overall"]), ("文献级", ref.get("document_level", {}).get("overall"))):
            if o and o["n"]:
                d = o["distance"]
                md.append(f"- {level_name}：最近的相关结果 {d['best_relevant']}；最靠前的无关结果 {d['best_irrelevant']}")
        md.append("")
    md += ["---", "说明：题数少时一道题的比重很大，结论按「x/n」理解，不要换算成精确的百分比。"]
    return "\n".join(md), full


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="切分方式 × 查询前缀 的对比实验")
    parser.add_argument("--eval-set", type=Path, action="append", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("evaluation/results"))
    args = parser.parse_args(argv)

    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    md, full = run(args.eval_set, embedder)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (args.out_dir / f"experiments-{stamp}.md").write_text(md, encoding="utf-8")
    (args.out_dir / f"experiments-{stamp}.json").write_text(json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    print(md)
    print(f"\n已写入 {args.out_dir / f'experiments-{stamp}.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
