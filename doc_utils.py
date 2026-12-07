def read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def read_pdf(path: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)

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