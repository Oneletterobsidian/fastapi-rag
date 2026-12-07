"""
test_patent_chunker.py

测试专利结构感知切分。

⚠️ SAMPLE 是按 CN 发明专利的常见格式编写的虚构文本（公开号、技术内容都是编的），
   只用来验证切分规则。真实 PDF 提取出的文本可能有页眉页脚、奇怪的换行，第 3 天用真实数据再验。
"""

import re

import pytest

from patent_chunker import (
    chunk_document,
    chunk_patent,
    parse_parent_claims,
)

SAMPLE = """\
权利要求书
1. 一种锂离子电池正极材料，包括磷酸铁锂颗粒，其特征在于，
所述磷酸铁锂颗粒表面包覆有碳层，所述碳层的厚度为2-5nm。
2. 根据权利要求1所述的正极材料，其特征在于，所述磷酸铁锂颗粒的粒径为200-500nm。
3. 根据权利要求1或2所述的正极材料，其特征在于，所述碳层由葡萄糖热解形成。
4. 根据权利要求1至3中任一项所述的正极材料，其特征在于，还包括掺杂元素镁。
说明书
一种锂离子电池正极材料
技术领域
[0001] 本发明涉及锂离子电池领域，具体涉及一种正极材料。
背景技术
[0002] 磷酸铁锂具有安全性高的优点，
但电子电导率低。
[0003] 现有技术通常采用碳包覆的方法改善导电性。
发明内容
[0004] 本发明的目的在于提供一种导电性更好的正极材料。
具体实施方式
[0005] 实施例1：按以下步骤制备：
1. 将磷酸铁锂与葡萄糖混合；
2. 在700℃下煅烧4小时。
【0006】实施例2与实施例1的区别在于煅烧温度为650℃。
"""


def _by_section(chunks, section):
    return [c for c in chunks if c.metadata["section"] == section]


# ---------------- 权利要求 ----------------

def test_one_chunk_per_claim_with_claim_number():
    claims = _by_section(chunk_patent(SAMPLE), "claims")
    assert [c.metadata["claim_no"] for c in claims] == [1, 2, 3, 4]
    assert claims[0].text.startswith("权利要求1：一种锂离子电池正极材料")
    # 跨行的权利要求被拼回一条，不会被截断
    assert "厚度为2-5nm" in claims[0].text


def test_dependent_claims_record_parent_claims():
    claims = {c.metadata["claim_no"]: c.metadata for c in _by_section(chunk_patent(SAMPLE), "claims")}
    assert "parent_claims" not in claims[1]          # 独立权利要求
    assert claims[2]["parent_claims"] == "1"
    assert claims[3]["parent_claims"] == "1,2"
    assert claims[4]["parent_claims"] == "1,2,3"


@pytest.mark.parametrize("body,expected", [
    ("根据权利要求1所述的电池", [1]),
    ("根据权利要求1或2所述的电池", [1, 2]),
    ("根据权利要求1至3中任一项所述的电池", [1, 2, 3]),
    ("根据权利要求2、5或7所述的电池", [2, 5, 7]),
    ("如权利要求3-5任一项所述的方法", [3, 4, 5]),
    ("采用如权利要求1-3任一所述的材料", [1, 2, 3]),   # 真实专利 CN114314548B 的写法
    ("根据权利要求2中任一所述的方法", [2]),
    ("一种电池，包括正极", []),
])
def test_parse_parent_claims(body, expected):
    assert parse_parent_claims(body) == expected


def test_numbered_steps_in_description_are_not_mistaken_for_claims():
    """说明书实施例里的「1. 将……混合」不能被当成权利要求"""
    claims = _by_section(chunk_patent(SAMPLE), "claims")
    assert len(claims) == 4
    assert not any("葡萄糖混合" in c.text for c in claims)


def test_long_claim_split_by_semicolon_with_preamble():
    features = "；".join(f"所述第{i}层的厚度为{i}0nm，材料为某种复合材料" for i in range(1, 30))
    text = f"1. 一种多层电极，包括集流体，其特征在于，{features}。\n"
    chunks = chunk_patent(text, max_chars=200)

    assert len(chunks) > 1
    assert all(c.metadata["claim_no"] == 1 for c in chunks)
    assert [c.metadata["claim_part"] for c in chunks] == list(range(1, len(chunks) + 1))
    for c in chunks:
        assert len(c.text) <= 200
        # 每一部分都带前序部分，单独看得懂
        assert c.text.startswith("权利要求1：一种多层电极，包括集流体，其特征在于，")
    # 所有特征都还在
    joined = "".join(chunks_text.split("其特征在于，", 1)[1] for chunks_text in (c.text for c in chunks))
    for i in range(1, 30):
        assert f"第{i}层" in joined


# ---------------- 说明书 ----------------

def test_paragraphs_keep_numbers_and_sections():
    desc = [c for c in chunk_patent(SAMPLE) if c.metadata["section"] != "claims"]
    sections = [(c.metadata["section"], c.metadata["para_start"], c.metadata["para_end"]) for c in desc]
    assert sections == [
        ("技术领域", 1, 1),
        ("背景技术", 2, 3),   # 同一章节内的短段落合并
        ("发明内容", 4, 4),   # 不跨章节合并
        ("具体实施方式", 5, 6),
    ]


def test_every_paragraph_number_is_covered_exactly_once():
    """评估按段落号标注证据，所以每个段落号必须恰好落在一个块里"""
    desc = [c for c in chunk_patent(SAMPLE) if c.metadata["section"] != "claims"]
    covered = []
    for c in desc:
        covered.extend(range(c.metadata["para_start"], c.metadata["para_end"] + 1))
    assert covered == [1, 2, 3, 4, 5, 6]


def test_fullwidth_paragraph_marks_and_line_breaks():
    chunks = chunk_patent(SAMPLE)
    last = [c for c in chunks if c.metadata.get("para_end") == 6][0]
    assert "[0006]实施例2" in last.text           # 【0006】统一成 [0006]
    background = [c for c in chunks if c.metadata.get("section") == "背景技术"][0]
    assert "安全性高的优点，但电子电导率低" in background.text   # 句中换行被拼回


def test_section_titles_are_not_left_in_paragraph_text():
    for c in chunk_patent(SAMPLE):
        for title in ("技术领域", "背景技术", "发明内容", "具体实施方式"):
            assert not re.search(rf"(^|。){title}$", c.text)


def test_long_paragraph_split_by_sentence_keeps_its_number():
    long_para = "这是一句关于正极材料制备工艺的说明。" * 40
    text = f"技术领域\n[0001] {long_para}\n[0002] 短段落。\n"
    chunks = chunk_patent(text, max_chars=200)
    first = [c for c in chunks if c.metadata["para_start"] == 1]
    assert len(first) > 1
    assert all(c.metadata["para_end"] == 1 and len(c.text) <= 200 for c in first)
    assert all(c.text.startswith("[0001]") for c in first)


def test_all_chunks_within_max_chars():
    for c in chunk_patent(SAMPLE, max_chars=120):
        assert len(c.text) <= 120


# ---------------- 退回固定长度 ----------------

def test_text_without_structure_falls_back_to_fixed():
    chunks = chunk_patent("这是一段没有任何专利结构的普通文字。" * 30)
    assert chunks and all(c.metadata == {"strategy": "fixed"} for c in chunks)


def test_office_action_uses_fixed_chunking_for_now():
    chunks = chunk_document(SAMPLE, "office_action")
    assert all(c.metadata["strategy"] == "fixed" for c in chunks)


def test_title_glued_to_last_claim_is_trimmed():
    """真实 PDF 里，说明书的发明名称夹在最后一条权利要求和「技术领域」之间"""
    text = (
        "1. 一种正极材料，包括磷酸铁锂。\n"
        "2. 根据权利要求1所述的正极材料，其特征在于，粒径为200-500nm。\n"
        "一种正极材料及其制备方法\n"
        "技术领域\n"
        "[0001] 本发明涉及电池领域。\n"
    )
    claims = [c for c in chunk_patent(text) if c.metadata["section"] == "claims"]
    assert claims[-1].text.endswith("粒径为200-500nm。")
    from patent_chunker import locate_units
    s, e = locate_units(text)[("claim", 2)]
    assert text[s:e].rstrip().endswith("500nm。")


def test_noisy_pdf_text_end_to_end():
    from doc_utils import clean_pdf_text
    from tests.test_doc_utils import TestCleanPdfText
    noisy = "1 . 一种正极材料， 包括磷酸铁锂。\n2 . 根据权利要求1所述的材料， 其特征在于， 碳含量为1 . 5wt%。\n" + TestCleanPdfText.NOISY.split("4 . ", 1)[1].split("\n", 1)[1]
    chunks = chunk_patent(clean_pdf_text(noisy))
    claims = [c for c in chunks if c.metadata["section"] == "claims"]
    assert [c.metadata["claim_no"] for c in claims] == [1, 2]
    assert "碳含量为1.5wt%。" in claims[1].text
    assert not any("CN 100000001 B" in c.text or "页" in c.text for c in chunks)
    covered = {n for c in chunks if c.metadata["section"] != "claims"
               for n in range(c.metadata["para_start"], c.metadata["para_end"] + 1)}
    assert covered == {1, 2}


def test_description_without_paragraph_numbers_is_not_dropped():
    """早年的 CN 说明书没有 [0001] 段落号：说明书按章节和句子切分，内容不能丢"""
    text = (
        "1. 一种正极材料，包括磷酸铁锂。\n"
        "技术领域\n本发明涉及电池领域。\n"
        "背景技术\n磷酸铁锂电导率低。现有技术采用碳包覆。\n"
        "具体实施方式\n将磷酸铁锂与葡萄糖混合后煅烧。\n"
    )
    chunks = chunk_patent(text)
    desc = [c for c in chunks if c.metadata["section"] != "claims"]
    assert [c.metadata["section"] for c in desc] == ["技术领域", "背景技术", "具体实施方式"]
    assert all(c.metadata.get("no_para_numbers") for c in desc)
    assert any("葡萄糖混合后煅烧" in c.text for c in desc)


def test_ocr_missing_first_claim_line_still_finds_later_claims():
    """扫描件 OCR 漏掉了「1.」那一行（CN102427130B 的实际情况）：从 2 开始、连着 3 才接受"""
    text = "一种复合材料，由磷酸铁锂颗粒组成。\n2.如权利要求1所述的材料，粒径为1μm。\n3.如权利要求1或2所述的材料，碳含量为2%。\n技术领域\n[0001]本发明涉及电池。\n"
    claims = [c for c in chunk_patent(text) if c.metadata["section"] == "claims"]
    assert [c.metadata["claim_no"] for c in claims] == [2, 3]


def test_single_stray_number_two_is_not_a_claim():
    text = "说明如下：\n2.将样品干燥。\n技术领域\n[0001]本发明涉及电池。\n"
    assert not [c for c in chunk_patent(text) if c.metadata["section"] == "claims"]


def test_decimal_at_line_start_is_not_a_claim_number():
    """CN109192953B 的实际情况：首页摘要里有一行以「1.8g/cm3」开头，曾被当成权利要求 1"""
    text = ("（57）摘要\n本发明的材料压实密度可达\n1.8g/cm3，倍率性能好。\n"
            "1.一种球形磷酸铁锂正极材料，包括碳层。\n2.根据权利要求1所述的材料，粒径为1μm。\n"
            "技术领域\n[0001]本发明涉及电池。\n")
    claims = [c for c in chunk_patent(text) if c.metadata["section"] == "claims"]
    assert claims[0].text.startswith("权利要求1：一种球形磷酸铁锂正极材料")
