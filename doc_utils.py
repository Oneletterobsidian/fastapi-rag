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
    # OCR 会把页眉识别成一整行：「CN104577119 B权利要求书1/1页」（扫描版 CN104577119B）
    re.compile(r"^\s*CN\s*\d[\d\s]*[A-Z]\d?\s*(?:权利要求书|说明书(?:附图|摘要)?)\s*\d+\s*/\s*\d+\s*页\s*$"),
)
# \u884c\u5185\u9875\u7709\uff1aOCR \u62fc\u884c\u65f6\u4f1a\u628a\u9875\u7709\u548c\u6b63\u6587\u62fc\u8fdb\u540c\u4e00\u884c\uff0c\u53ea\u80fd\u5728\u884c\u5185\u5220\u9664\u3002
# - \u65e9\u5e74\u683c\u5f0f\u300c200710062543.6\u6743\u5229\u8981\u6c42\u4e66\u7b2c2/2\u9875\u300d\uff08\u7533\u8bf7\u53f7 + \u7ae0\u8282 + \u7b2c n/m \u9875\uff0cCN101152961A\uff09
# - \u65b0\u683c\u5f0f\u300cCN104577119 B\u8bf4\u660e\u4e661/3\u9875\u300d
_INLINE_PAGE_HEADER = re.compile(
    r"(?:\d{12}\.[\dX]|CN\s*\d{7,10}\s*[A-Z]\d?)\s*(?:\u6743\u5229\u8981\u6c42\u4e66|\u8bf4\u660e\u4e66(?:\u9644\u56fe|\u6458\u8981)?)\s*\u7b2c?\s*\d+\s*/\s*\d+\s*\u9875"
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
    text = _INLINE_PAGE_HEADER.sub("", text)
    lines = [line for line in text.splitlines()
             if not any(p.match(line) for p in _PAGE_HEADER_LINES)]
    out = []
    for line in lines:
        line = _SPLIT_DECIMAL.sub(".", line)
        line = _SPACE_BETWEEN_CJK.sub("", line)
        line = _SPACE_AROUND_CJK_PUNCT.sub("", line)
        line = _MULTI_SPACE.sub(" ", line).strip()
        if line:    # 空行没有结构信息；删掉页眉后整行为空的也一并去掉
            out.append(line)
    return "\n".join(out)


# ---------------- PDF 文字提取（含 OCR 兜底） ----------------
# 早年（约 2016 年前）的 CN 专利 PDF 每页是一张扫描图，没有文字层，pypdf 提取出 0 个字。
# 这时改用 OCR（rapidocr + pypdfium2，见 requirements-ocr.txt）。OCR 是可选依赖：
# 没装时返回空文字，调用方按「可能是扫描件」处理。线上 Docker 镜像不包含它（opencv 需要 libGL）。

MIN_CHARS_PER_PAGE = 50     # 平均每页少于这么多字，就认为没有文字层


def _ocr_cache_path(path: str):
    import hashlib
    import os
    from pathlib import Path
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return Path(os.getenv("OCR_CACHE_DIR", "data/ocr_cache")) / f"{digest}.txt"


def _ocr_lines(image, engine) -> list[str]:
    """把 OCR 识别出的文本框按位置拼成行：同一行的框按横坐标排序。"""
    result, _ = engine(image)
    boxes = []
    for box, text, _conf in (result or []):
        ys = [p[1] for p in box]
        boxes.append((min(ys), max(ys), min(p[0] for p in box), text))
    boxes.sort(key=lambda b: (b[0], b[2]))
    lines, current, bottom = [], [], 0.0
    for top, bot, left, text in boxes:
        # 新框的上沿低于当前行下沿减去半个字高，就算新的一行
        if current and top > bottom - (bot - top) * 0.5:
            lines.append(current)
            current, bottom = [], 0.0
        current.append((left, text))
        bottom = max(bottom, bot)
    if current:
        lines.append(current)
    return ["".join(t for _, t in sorted(line)) for line in lines]


def ocr_pdf(path: str) -> str:
    """OCR 整个 PDF；结果按文件内容哈希缓存，同一个文件只识别一次。没装 OCR 依赖时返回空字符串。"""
    cache = _ocr_cache_path(path)
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    try:
        import numpy as np
        import pypdfium2 as pdfium
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return ""
    engine = RapidOCR()
    pdf = pdfium.PdfDocument(path)
    pages = ["\n".join(_ocr_lines(np.array(pdf[i].render(scale=2).to_pil()), engine)) for i in range(len(pdf))]
    text = "\n".join(pages)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(text, encoding="utf-8")
    return text


def extract_pdf_text(path: str) -> tuple[str, str]:
    """返回 (未清洗的原始文字, 提取方式 "text" / "ocr")。首页著录项目解析需要未清洗的文字。"""
    from pypdf import PdfReader
    reader = PdfReader(path)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    if len(text.strip()) >= MIN_CHARS_PER_PAGE * max(len(reader.pages), 1):
        return text, "text"
    ocr_text = ocr_pdf(path)
    return (ocr_text, "ocr") if ocr_text.strip() else (text, "text")


def read_pdf(path: str) -> str:
    return clean_pdf_text(extract_pdf_text(path)[0])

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