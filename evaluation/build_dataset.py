"""
evaluation/build_dataset.py

把手动下载的专利 PDF 整理成「文献级」评估集，并列出还缺哪些对比文件。

标准答案的来源：中国授权公告文本（B）首页的「(56)对比文件」，即审查员检索后实际引用的文献。
它不是我们自己标的，所以评估不存在「自己出题自己判卷」。

流程：
1. 读取 --pdf-dir 下的每个 PDF：提取文字（用于首页解析）+ 清洗后的正文（用于切分）。
2. 从文件名或页眉识别公开号；从首页解析「(56)对比文件」里的 CN 文献。
3. 检查每篇的解析质量：权利要求、段落号是否连续、正文长度。
4. 查询 = 至少引用了 --min-cited 篇 CN 文献的授权专利（B）；它的标准答案 = 这些被引用的文献。
   同一件申请的 A、B 公开号数字相同，按「CN + 数字」匹配，下载哪个版本都算。
5. 输出：
   - <out>/eval_set_doc.json：评估集（文献级），语料路径指向 PDF；
   - <out>/dataset_report.json + 控制台：每篇的解析情况、每个查询缺哪些对比文件。

用法：
    python -m evaluation.build_dataset --pdf-dir data/raw_pdfs --out data
"""

import argparse
import json
import os
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from doc_utils import clean_pdf_text, extract_pdf_text
from patent_chunker import chunk_patent, extract_claims, locate_units

_PUB_IN_NAME = re.compile(r"(CN)\s*(\d{7,10})\s*([A-Z])(\d?)", re.IGNORECASE)
_PUB_HEADER_LINE = re.compile(r"(?m)^\s*CN\s*(\d{7,10})\s*([A-Z])\d?\s*$")
# (56)对比文件 之后、下一个著录项目「(5x)」或「审查员」之前
_CITED_BLOCK = re.compile(r"\(56\)\s*对比文件(.*?)(?=\(\d{2}\)|审查员|$)", re.S)
_CITED_ENTRY = re.compile(r"\b(CN|US|JP|WO|EP|KR|DE|TW|GB|FR)\s*(\d[\d\s]{5,14}\d)\s*([A-Z]\d?)\b")


@dataclass
class PatentRecord:
    file: str
    publication_number: str | None
    root: str | None                     # CN + 数字，A / B 共用
    kind: str | None                     # A / B / U ...
    extraction: str = "text"              # text：PDF 文字层；ocr：扫描件经 OCR
    cited_cn: list[str] = field(default_factory=list)       # 被引用的 CN 文献（root）
    cited_other: list[str] = field(default_factory=list)    # 外文文献，评估时排除
    claims: int = 0
    paragraphs: int = 0
    missing_paragraphs: list[int] = field(default_factory=list)
    chunks: int = 0
    chars: int = 0
    claim1: str = ""
    problems: list[str] = field(default_factory=list)    # 严重：不进语料
    warnings: list[str] = field(default_factory=list)    # 提醒：仍进语料（文献级评估不需要段落号）


def root_of(pub: str) -> str:
    m = _PUB_IN_NAME.search(pub.replace(" ", ""))
    return f"CN{m.group(2)}" if m else pub


def parse_publication_number(filename: str, raw_text: str) -> tuple[str | None, str | None]:
    """先看文件名（Google Patents 下载的文件名就是公开号），再看每页页眉「CN 114314548 B」。"""
    m = _PUB_IN_NAME.search(Path(filename).stem)
    if m:
        return f"CN{m.group(2)}{m.group(3).upper()}{m.group(4)}", m.group(3).upper()
    headers = Counter((d, k) for d, k in _PUB_HEADER_LINE.findall(raw_text))
    if headers:
        (digits, kind), _ = headers.most_common(1)[0]
        return f"CN{digits}{kind}", kind
    return None, None


def parse_cited_references(raw_text: str) -> tuple[list[str], list[str]]:
    """解析首页「(56)对比文件」。返回 (CN 文献 root 列表, 外文文献列表)，按出现顺序去重。"""
    m = _CITED_BLOCK.search(raw_text)
    if not m:
        return [], []
    cn, other = [], []
    for country, digits, kind in _CITED_ENTRY.findall(m.group(1)):
        digits = re.sub(r"\s+", "", digits)
        if country == "CN":
            cn.append(f"CN{digits}")
        else:
            other.append(f"{country}{digits}{kind}")
    return list(dict.fromkeys(cn)), list(dict.fromkeys(other))


def inspect_pdf(path: Path) -> tuple[PatentRecord, str]:
    raw, extraction = extract_pdf_text(str(path))
    text = clean_pdf_text(raw)
    pub, kind = parse_publication_number(path.name, raw)
    cited_cn, cited_other = parse_cited_references(raw)

    claims = extract_claims(text)
    units = locate_units(text)
    paras = sorted(n for k, n in units if k == "para")
    rec = PatentRecord(
        file=path.name, publication_number=pub, root=root_of(pub) if pub else None, kind=kind, extraction=extraction,
        cited_cn=[c for c in cited_cn if c != (root_of(pub) if pub else None)], cited_other=cited_other,
        claims=len(claims), paragraphs=len(paras),
        missing_paragraphs=sorted(set(range(1, paras[-1] + 1)) - set(paras)) if paras else [],
        chunks=len(chunk_patent(text)), chars=len(text),
        claim1=claims[0][1] if claims else "",
    )
    if not pub:
        rec.problems.append("识别不出公开号（建议把文件名改成公开号，例如 CN114314548B.pdf）")
    if len(text.strip()) < 500:
        rec.problems.append("几乎没有提取到文字，可能是扫描件（OCR 依赖见 requirements-ocr.txt）")
    if not claims and not paras:
        rec.problems.append("没有识别出权利要求，也没有段落号")
    elif not claims:
        rec.warnings.append("没有识别出权利要求（可能是 OCR 漏识别），只用说明书参与文献级评估")
    if not paras:
        rec.warnings.append("没有段落号（早年专利常见），说明书按章节和句子切分，只能用于文献级评估")
    if rec.missing_paragraphs:
        rec.warnings.append(f"段落号不连续，缺 {rec.missing_paragraphs[:10]}")
    return rec, text


def build(records: list[PatentRecord], pdf_dir_rel: str, min_cited: int,
          query_filter: set[str] | None = None) -> tuple[dict, dict]:
    """query_filter：只把这些公开号当作查询。对比文件本身也可能是授权专利、首页也有 (56)，
    不限定的话它们也会变成题目，而它们引用的文献我们并没有下载。"""
    """纯函数：根据解析结果生成评估集和报告。"""
    by_root: dict[str, list[PatentRecord]] = {}
    for r in records:
        if r.root:
            by_root.setdefault(r.root, []).append(r)

    corpus = [
        {"publication_number": r.publication_number, "root": r.root, "kind": r.kind,
         "path": f"{pdf_dir_rel}/{r.file}", "doc_type": "patent"}
        for r in records if r.publication_number and not r.problems
    ]
    usable_roots = {c["root"] for c in corpus}

    items, queries, missing_all = [], [], {}
    for r in sorted(records, key=lambda x: x.publication_number or ""):
        if r.kind != "B" or len(r.cited_cn) < min_cited:
            continue
        if query_filter is not None and r.publication_number not in query_filter:
            continue
        present = [c for c in r.cited_cn if c in usable_roots]
        missing = [c for c in r.cited_cn if c not in usable_roots]
        queries.append({"query": r.publication_number, "cited_cn": r.cited_cn,
                        "present": present, "missing": missing, "cited_other_excluded": r.cited_other})
        for c in missing:
            missing_all.setdefault(c, []).append(r.publication_number)
        if not present or r.problems or not r.claim1:
            continue
        evidence = [{"publication_number": d.publication_number}
                    for c in present for d in by_root[c] if d.publication_number in {x["publication_number"] for x in corpus}]
        items.append({
            "id": f"D-{len(items) + 1:03d}",
            "scenario": "B-doc",
            "level": "document",
            "query": r.claim1,
            "query_publication_number": r.publication_number,
            # 检索时排除查询专利自己（包括它的 A 版），否则会检索到自己
            "exclude_roots": [r.root],
            "evidence": evidence,
            "cited_total": len(r.cited_cn),
            "cited_in_corpus": len(present),
            "note": "标准答案来自授权公告文本首页「(56)对比文件」中的 CN 文献；查询为授权版权利要求 1",
        })

    query_roots = {root_of(q["query"]) for q in queries}
    cited_roots = {c for q in queries for c in q["cited_cn"]}
    eval_set = {
        "description": "文献级评估集：审查员引用的 CN 对比文件（授权文本首页 (56)），由 build_dataset.py 生成",
        "corpus": corpus,
        "items": items,
    }
    report = {
        "pdfs": len(records),
        "usable_in_corpus": len(corpus),
        "with_problems": [asdict(r) | {"claim1": r.claim1[:60]} for r in records if r.problems],
        "with_warnings": [{"file": r.file, "warnings": r.warnings} for r in records if r.warnings],
        "queries": queries,
        "eval_items": len(items),
        "to_download": [{"root": k, "cited_by": v} for k, v in sorted(missing_all.items())],
        "distractors": len([c for c in corpus if c["root"] not in query_roots | cited_roots]),
        "documents": [{k: v for k, v in asdict(r).items() if k != "claim1"} for r in records],
    }
    return eval_set, report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="把专利 PDF 整理成文献级评估集")
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/raw_pdfs"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--min-cited", type=int, default=2, help="查询专利至少引用多少篇 CN 文献")
    parser.add_argument("--queries", type=Path, help="只用这些查询专利：每行一个公开号（例如 CN106340639B）")
    args = parser.parse_args(argv)

    pdfs = sorted(args.pdf_dir.glob("*.pdf"))
    if not pdfs:
        print(f"{args.pdf_dir} 下没有 PDF")
        return 1
    records = []
    for p in pdfs:
        try:
            records.append(inspect_pdf(p)[0])
        except Exception as exc:
            records.append(PatentRecord(file=p.name, publication_number=None, root=None, kind=None,
                                        problems=[f"解析失败：{type(exc).__name__}: {exc}"]))

    # 评估集里的语料路径相对于评估集文件所在目录
    rel = Path(os.path.relpath(args.pdf_dir.resolve(), args.out.resolve()))
    query_filter = None
    if args.queries:
        query_filter = {l.strip() for l in args.queries.read_text(encoding="utf-8").splitlines()
                   if l.strip() and not l.startswith("#")}
    eval_set, report = build(records, rel.as_posix(), args.min_cited, query_filter)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "eval_set_doc.json").write_text(json.dumps(eval_set, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"PDF {report['pdfs']} 篇，可用 {report['usable_in_corpus']} 篇，有问题 {len(report['with_problems'])} 篇")
    for r in records:
        flag = ("  [!] " + "；".join(r.problems)) if r.problems else ("  [提醒] " + "；".join(r.warnings) if r.warnings else "")
        print(f"  {r.file}: {r.publication_number} [{r.extraction}] | 权利要求 {r.claims} | 段落 {r.paragraphs} | "
              f"(56) CN {len(r.cited_cn)} 篇 {r.cited_cn} 外文 {len(r.cited_other)}{flag}")
    print(f"\n查询（引用 CN ≥ {args.min_cited} 篇的授权专利）：{len(report['queries'])} 个，"
          f"已能生成评估题 {report['eval_items']} 道；干扰项 {report['distractors']} 篇")
    if report["to_download"]:
        print("\n还需要下载的对比文件（A 版或 B 版都可以）：")
        for d in report["to_download"]:
            print(f"  {d['root']}  <- 被 {', '.join(d['cited_by'])} 引用")
    print(f"\n已写入 {args.out / 'eval_set_doc.json'} 和 {args.out / 'dataset_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
