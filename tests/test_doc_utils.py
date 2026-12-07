"""
test_doc_utils.py

测试doc_utils.py里的parse_document和split_text这两个核心函数。
这两个函数都是纯逻辑（不依赖数据库、不依赖网络、不依赖AI模型），
所以这里完全不需要用mock，直接测真实的函数行为就行——这是最"便宜"、最应该优先写的一类测试。
"""

import pytest
from doc_utils import parse_document, split_text


class TestSplitText:
    """测试文本切块逻辑，重点覆盖边界情况"""

    def test_empty_text_returns_empty_list(self):
        """空文本应该切出0块，而不是报错或者返回一个空字符串的块"""
        assert split_text("") == []

    def test_text_shorter_than_chunk_size_returns_single_chunk(self):
        """文本长度小于chunk_size时，应该整个作为一块，不需要切分"""
        text = "这是一段很短的文本"
        chunks = split_text(text, chunk_size=300, overlap=50)
        assert chunks == [text]

    def test_text_exactly_chunk_size_has_no_redundant_tail_chunk(self):
        """
        D1：原来这里断言会切出 [300, 50] 两块，第二块完全被第一块包含，
        等于把 bug 写成了期望行为。重复的尾块会占掉 top-k 的检索名额。
        修复后：某一块已经到达文本末尾就停止。
        """
        text = "a" * 300
        assert split_text(text, chunk_size=300, overlap=50) == [text]

    def test_no_chunk_is_fully_contained_in_previous_one(self):
        for length in (299, 300, 301, 549, 550, 551, 1000):
            text = "".join(chr(0x4E00 + i % 500) for i in range(length))
            chunks = split_text(text, chunk_size=300, overlap=50)
            assert "".join(c[50:] if i else c for i, c in enumerate(chunks)) == text
            for prev, cur in zip(chunks, chunks[1:]):
                assert len(cur) > 50, f"length={length} 出现了只有重叠部分的尾块"

    @pytest.mark.parametrize("chunk_size,overlap", [(50, 50), (50, 60), (0, 0), (10, -1)])
    def test_invalid_parameters_raise_instead_of_looping_forever(self, chunk_size, overlap):
        """D2：原来 overlap >= chunk_size 时死循环"""
        with pytest.raises(ValueError):
            split_text("abc" * 10, chunk_size=chunk_size, overlap=overlap)

    def test_adjacent_chunks_have_overlap(self):
        """核心逻辑验证：相邻两块之间应该有overlap指定长度的重叠部分，
        这是为了避免在句子中间切断导致语义丢失"""
        text = "a" * 350
        chunks = split_text(text, chunk_size=300, overlap=50)
        assert len(chunks) == 2
        # 第二块应该从 250 (=300-50) 开始，而不是从300开始，验证确实有重叠
        assert chunks[1] == text[250:550]

    def test_custom_chunk_size_and_overlap_values(self):
        """用更小的数字手动验证切块的具体位置是否符合预期，逻辑上更容易肉眼核对"""
        text = "0123456789"
        chunks = split_text(text, chunk_size=4, overlap=1)
        # start=0: "0123" | start=3: "3456" | start=6: "6789"（已到末尾，停止）
        # 修复前还会多出一个只有 "9" 的尾块（D1）
        assert chunks == ["0123", "3456", "6789"]


class TestParseDocument:
    """测试文档解析：格式路由 + 真实文件读取（用pytest的tmp_path生成临时测试文件）"""

    def test_txt_file_reads_correctly(self, tmp_path):
        file_path = tmp_path / "sample.txt"
        file_path.write_text("这是测试内容", encoding="utf-8")

        result = parse_document(str(file_path))

        assert result == "这是测试内容"

    def test_docx_file_reads_correctly(self, tmp_path):
        """用python-docx库真实创建一个docx文件，再验证我们自己的parse_document能读出来
        这是一个真实的"往返测试"（round-trip test），不需要mock"""
        from docx import Document

        doc = Document()
        doc.add_paragraph("第一段内容")
        doc.add_paragraph("第二段内容")
        file_path = tmp_path / "sample.docx"
        doc.save(str(file_path))

        result = parse_document(str(file_path))

        assert "第一段内容" in result
        assert "第二段内容" in result

    def test_pdf_file_with_no_extractable_text_returns_empty_string(self, tmp_path):
        """边界情况：一个没有文字内容的空白PDF页面，extract_text()会返回None，
        doc_utils.py里用了 `or ""` 兜底，验证这个兜底逻辑真的生效，不会报错"""
        from pypdf import PdfWriter

        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        file_path = tmp_path / "sample.pdf"
        with open(file_path, "wb") as f:
            writer.write(f)

        result = parse_document(str(file_path))

        assert result == ""

    def test_unsupported_format_raises_value_error(self, tmp_path):
        """不支持的格式应该明确报错，而不是静默失败或者返回奇怪的结果"""
        file_path = tmp_path / "sample.xyz"
        file_path.write_text("内容", encoding="utf-8")

        with pytest.raises(ValueError, match="不支持的文件格式"):
            parse_document(str(file_path))


class TestCleanPdfText:
    """PDF 文本清洗。样例按真实 CN 专利 PDF（pypdf 提取）的噪声形态编写，内容是虚构的。"""

    NOISY = (
        "4 . 根据权利要求1所述的材料， 其特征在于， 粒径为0 . 1\u20110 . 8\u00b5m。\n"
        "权\u3000利\u3000要\u3000求\u3000书 1/1 页\n"
        "2\n"
        "CN 100000001 B\n"
        "一种正极材料\n"
        "技术领域\n"
        "[0001] 本发明涉及新能源材料及其制 备技术领域， 1C的放电容量140 . 5  mAh。\n"
        "说\u3000明\u3000书 1/5 页\n"
        "3\n"
        "CN 100000001 B\n"
        "[0002] 现有技术中的钛、 锆掺杂效果有限。\n"
    )

    def test_page_headers_and_page_numbers_removed(self):
        from doc_utils import clean_pdf_text
        cleaned = clean_pdf_text(self.NOISY)
        assert "CN 100000001 B" not in cleaned
        assert "1/1 页" not in cleaned and "1/5 页" not in cleaned
        assert "\n2\n" not in cleaned and "\n3\n" not in cleaned

    def test_split_numbers_and_cjk_spaces_rejoined(self):
        from doc_utils import clean_pdf_text
        cleaned = clean_pdf_text(self.NOISY)
        assert "粒径为0.1-0.8\u00b5m" in cleaned          # 数字、不换行连字符
        assert "140.5 mAh" in cleaned                       # 数字修复，多余空格合并
        assert "制备技术领域，1C" in cleaned                # 中文之间、中文标点后的空格
        assert "钛、锆" in cleaned

    def test_structure_lines_are_kept(self):
        """清洗不能破坏后续按行识别结构所依赖的东西"""
        from doc_utils import clean_pdf_text
        lines = clean_pdf_text(self.NOISY).splitlines()
        assert "技术领域" in lines
        assert any(l.startswith("4.") or l.startswith("4 .") for l in lines)
        assert any(l.startswith("[0001]") for l in lines)

    def test_english_words_keep_their_spaces(self):
        from doc_utils import clean_pdf_text
        assert clean_pdf_text("J. Goodenough reported LiFePO4") == "J. Goodenough reported LiFePO4"


class TestPdfExtractionFallback:
    def test_ocr_style_header_line_removed(self):
        from doc_utils import clean_pdf_text
        text = "CN104577119 B权利要求书1/1页\n1.一种正极材料。\nCN104577119 B说明书1/3页\n技术领域"
        assert clean_pdf_text(text).splitlines() == ["1.一种正极材料。", "技术领域"]

    def _blank_pdf(self, tmp_path):
        from pypdf import PdfWriter
        w = PdfWriter()
        w.add_blank_page(width=200, height=200)
        p = tmp_path / "scan.pdf"
        with open(p, "wb") as f:
            w.write(f)
        return str(p)

    def test_falls_back_to_ocr_when_no_text_layer(self, tmp_path, monkeypatch):
        import doc_utils
        monkeypatch.setattr(doc_utils, "ocr_pdf", lambda path: "1.一种正极材料，包括磷酸铁锂。")
        assert doc_utils.extract_pdf_text(self._blank_pdf(tmp_path)) == ("1.一种正极材料，包括磷酸铁锂。", "ocr")

    def test_empty_when_ocr_unavailable(self, tmp_path, monkeypatch):
        import doc_utils
        monkeypatch.setattr(doc_utils, "ocr_pdf", lambda path: "")
        text, method = doc_utils.extract_pdf_text(self._blank_pdf(tmp_path))
        assert text.strip() == "" and method == "text"


def test_inline_page_headers_removed():
    """OCR 把页眉和正文拼进同一行（CN101152961A 的实际情况）"""
    from doc_utils import clean_pdf_text
    assert clean_pdf_text("热速率升温，于200710062543.6说明书第2/5页450-750℃恒温") == "热速率升温，于450-750℃恒温"
    assert clean_pdf_text("磨前，还加200710062543.6权利要求书第2/2页入掺杂金属") == "磨前，还加入掺杂金属"
    assert clean_pdf_text("锂的SEM图。CN104577119 B说明书附图1/2页图2为") == "锂的SEM图。图2为"
