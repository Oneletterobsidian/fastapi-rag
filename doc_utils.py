import re

def read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

# ---------------- PDF 文本清洗 ----------------
# 规则来自对真实 CN 专利 PDF（CN114314548B，pypdf 提取）的检查，只针对确认存在的噪声：
# - 每页的页眉「CN 114314548 B」、独立一行的页码「2」
# - 页眉「权　利　要　求　书 1/1 页」「说　明　书 2/5 页」「说　明　书　附　图 1/3 页」（字间是全角空格）
# - 数字被拆开：「0 . 1」「140 . 5」（该文件中有 147 处）
# - 中文字符、中文标点之间多出的空格：「制 备」「钛、 锆」
# - 不换行空格 U+00A0、全角空格 U+3000、不换行连字符 U+2011（「0.1‑0.8µm」）

_PAGE_HEADER_LINES = (
    re.compile(r"^\s*CN\s*\d[\d\s]*[A-Z]\d?\s*$"),                   # CN 114314548 B
    re.compile(r"^\s*\d{1,3}\s*$"),                                   # 页码
    re.compile(r"^\s*(?:权\s*利\s*要\s*求\s*书|说\s*明\s*书(?:\s*附\s*图|\s*摘\s*要)?)"
               r"\s*\d+\s*/\s*\d+\s*页\s*$"),                         # 说　明　书 2/5 页
)
_CJK = r"\u3000-\u303f\u4e00-\u9fff\uff00-\uffef"
_SPACE_BETWEEN_CJK = re.compile(rf"(?<=[{_CJK}])[ \t]+(?=[{_CJK}])")
# 中文全角标点前后的空格一律是噪声，不管另一侧是不是中文（例如「领域， 1C」）
_CJK_PUNCT = r"\u3000-\u303f\uff00-\uffef"
_SPACE_AROUND_CJK_PUNCT = re.compile(rf"(?<=[{_CJK_PUNCT}])[ \t]+|[ \t]+(?=[{_CJK_PUNCT}])")
_SPLIT_DECIMAL = re.compile(r"(?<=\d)[ \t]*\.[ \t]*(?=\d)")
_MULTI_SPACE = re.compile(r"[ \t]{2,}")


def clean_pdf_text(text: str) -> str:
    """清洗 pypdf 从专利 PDF 提取出的文字。保留换行：后续的结构识别是按行进行的。"""
    text = text.replace("\u00a0", " ").replace("\u3000", " ").replace("\u2011", "-")
    lines = [line for line in text.splitlines()
             if not any(p.match(line) for p in _PAGE_HEADER_LINES)]
    out = []
    for line in lines:
        line = _SPLIT_DECIMAL.sub(".", line)
        line = _SPACE_BETWEEN_CJK.sub("", line)
        line = _SPACE_AROUND_CJK_PUNCT.sub("", line)
        line = _MULTI_SPACE.sub(" ", line)
        out.append(line.strip())
    return "\n".join(out)


def read_pdf(path: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(path)
    return clean_pdf_text("\n".join(page.extract_text() or "" for page in reader.pages))

def read_docx(path: str) -> str:
    from docx import Document
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

def parse_document(path: str) -> str:
    """根据文件后缀自动选择解析方式"""
    if path.endswith(".txt"):
        return read_txt(path)
    elif path.endswith(".pdf"):
        return read_pdf(path)
    elif path.endswith(".docx"):
        return read_docx(path)
    else:
        raise ValueError(f"不支持的文件格式：{path}")

def split_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """
    把长文本切成固定大小的块，相邻块之间有重叠（固定长度切分，第 3 天作为对照组）。
    chunk_size: 每块最大字符数
    overlap:    相邻块重叠的字符数（避免在句子中间切断导致语义丢失）

    修复（第 1 天 D1、D2）：
    - D1：原来最后一块经常完全落在上一块里（300 字切出 [300, 50]）。现在这一块到达文本末尾就停止。
    - D2：原来 overlap >= chunk_size 时步长 <= 0，死循环。现在直接报参数错误。
    """
    return [text[s:e] for s, e in split_text_spans(len(text), chunk_size, overlap)]


def split_text_spans(length: int, chunk_size: int = 300, overlap: int = 50) -> list[tuple[int, int]]:
    """固定长度切分的每一块在原文中的位置 [start, end)。

    评估时要靠它判断一个固定长度的块覆盖了原文的哪些段落（这种块没有段落号元数据）。
    split_text 也基于它实现，保证两边的切分完全一致。
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size 必须大于 0，当前为 {chunk_size}")
    if not 0 <= overlap < chunk_size:
        raise ValueError(f"overlap 必须满足 0 <= overlap < chunk_size，当前为 {overlap}")

    spans = []
    start = 0
    while start < length:
        end = min(start + chunk_size, length)
        spans.append((start, end))
        if end >= length:
            break
        start = end - overlap
    return spans