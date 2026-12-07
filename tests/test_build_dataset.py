"""
test_build_dataset.py

测试评估集构建脚本的解析和组装逻辑。首页样例按真实 CN 授权文本（pypdf 提取）的形态编写，
公开号都是虚构的。
"""

from evaluation.build_dataset import (
    PatentRecord,
    build,
    parse_cited_references,
    parse_publication_number,
    root_of,
)

FRONT_PAGE = """(19)国家知识产权局
(12)发明专利
(10)授权公告号
(45)授权公告日
(21)申请号 202100000001.0
(65)同一申请的已公布的文献号
申请公布号 CN 100000001 A
(56)对比文件
CN  100000010  A,2018.10.19
CN 100000011 B,2015.03.04
US  2009220858  A1,2009.09.03
CN  100000010  A,2018.10.19
审查员  张三
(54)发明名称
一种正极材料
"""


def test_parse_cited_references_cn_and_foreign():
    cn, other = parse_cited_references(FRONT_PAGE)
    assert cn == ["CN100000010", "CN100000011"]      # 去重、保持顺序、A/B 统一成 root
    assert other == ["US2009220858A1"]


def test_parse_cited_references_when_absent():
    assert parse_cited_references("(19)国家知识产权局\n(54)发明名称") == ([], [])


def test_cited_block_stops_at_next_field():
    """「(54)发明名称」之后的公开号不能被当成对比文件"""
    text = FRONT_PAGE + "\n(57)摘要\n与 CN 100000099 A 相比……"
    cn, _ = parse_cited_references(text)
    assert "CN100000099" not in cn


def test_publication_number_from_filename_then_header():
    assert parse_publication_number("CN114314548B.pdf", "") == ("CN114314548B", "B")
    assert parse_publication_number("cn114314548a.pdf", "") == ("CN114314548A", "A")
    raw = "正文\nCN 100000001 B\n正文\nCN 100000001 B\n"
    assert parse_publication_number("download (3).pdf", raw) == ("CN100000001B", "B")
    assert parse_publication_number("x.pdf", "没有页眉") == (None, None)


def test_root_ignores_kind_code():
    assert root_of("CN114314548A") == root_of("CN114314548B") == "CN114314548"


def _rec(pub, kind, cited=(), **kw):
    return PatentRecord(file=f"{pub}.pdf", publication_number=pub, root=root_of(pub), kind=kind,
                        cited_cn=list(cited), claims=3, paragraphs=20, claim1=f"{pub} 的权利要求1", **kw)


def test_build_resolves_a_or_b_versions_and_lists_missing():
    records = [
        _rec("CN100000001B", "B", cited=["CN100000010", "CN100000011", "CN100000012"]),
        _rec("CN100000010A", "A"),            # 被引用的是 A，下载的也是 A
        _rec("CN100000011B", "B"),            # 被引用的是 B 号段，下载的是 B
        _rec("CN100000099B", "B"),            # 干扰项：没被任何查询引用
    ]
    eval_set, report = build(records, "raw_pdfs", min_cited=2)

    assert len(eval_set["items"]) == 1
    item = eval_set["items"][0]
    assert item["query"] == "CN100000001B 的权利要求1"
    assert item["exclude_roots"] == ["CN100000001"]
    assert {e["publication_number"] for e in item["evidence"]} == {"CN100000010A", "CN100000011B"}
    assert item["cited_total"] == 3 and item["cited_in_corpus"] == 2
    assert report["to_download"] == [{"root": "CN100000012", "cited_by": ["CN100000001B"]}]
    assert report["distractors"] == 1
    assert {c["path"] for c in eval_set["corpus"]} >= {"raw_pdfs/CN100000001B.pdf"}


def test_build_skips_queries_below_min_cited_and_problem_docs():
    records = [
        _rec("CN100000002B", "B", cited=["CN100000020"]),                         # 只引用 1 篇
        _rec("CN100000003B", "B", cited=["CN100000030", "CN100000031"], problems=["没有识别出段落号"]),
        _rec("CN100000030A", "A"),
        _rec("CN100000031A", "A"),
        _rec("CN100000004A", "A", cited=["CN100000030", "CN100000031"]),          # A 版首页没有审查员引用的意义
    ]
    eval_set, report = build(records, "raw_pdfs", min_cited=2)
    assert eval_set["items"] == []
    assert [q["query"] for q in report["queries"]] == ["CN100000003B"]   # 列出了，但有问题，不生成题目
    assert "CN100000003B" not in {c["publication_number"] for c in eval_set["corpus"]}


def test_warnings_keep_document_in_corpus():
    """没有段落号只是提醒：文献级评估不需要段落号，文档仍然进语料"""
    old = _rec("CN101000001A", "A", warnings=["没有段落号"])
    eval_set, report = build([old], "raw_pdfs", min_cited=2)
    assert [c["publication_number"] for c in eval_set["corpus"]] == ["CN101000001A"]
    assert report["with_warnings"] == [{"file": "CN101000001A.pdf", "warnings": ["没有段落号"]}]


def test_queries_restricts_which_patents_become_questions():
    """被引用的对比文件本身也可能是授权专利、首页也有 (56)，不能让它也变成题目"""
    records = [
        _rec("CN100000001B", "B", cited=["CN100000010", "CN100000011"]),
        _rec("CN100000010B", "B", cited=["CN100000077", "CN100000078"]),   # 对比文件，自己也有 (56)
        _rec("CN100000011A", "A"),
    ]
    eval_set, report = build(records, "raw_pdfs", min_cited=2, query_filter={"CN100000001B"})
    assert [q["query"] for q in report["queries"]] == ["CN100000001B"]
    assert [i["query_publication_number"] for i in eval_set["items"]] == ["CN100000001B"]
    assert report["to_download"] == []
