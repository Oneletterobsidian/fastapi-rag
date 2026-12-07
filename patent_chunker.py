"""
patent_chunker.py

中国专利文本的结构感知切分（第 1 天 D3）。

切分单位：
- 权利要求书：一条权利要求一块。超长的权利要求按「；」拆成多个特征组，
  每一部分都拼上前序部分（「其特征在于」之前的内容），保证单独看得懂。
- 说明书：按段落号 [0001] / 【0001】 切。同一章节内相邻的短段落合并到 max_chars 以内，
  不跨章节合并；超长段落按句子拆开。

每块都带元数据，用于溯源和评估（证据按「公开号 + 段落号」标注，与切分方式无关）：
- strategy：structural / fixed
- section：claims 或说明书章节名（技术领域、背景技术……）
- claim_no、claim_part、parent_claims（从属权利要求引用的权利要求，例如 "1,2"）
- para_start、para_end：这一块覆盖的说明书段落号范围

文本中找不到任何结构时，退回固定长度切分。

⚠️ 规则是按 CN 专利的常见格式写的，测试用的是编写的样例文本。真实 PDF 提取出的文本
   （换行位置、页眉页脚）可能不同，拿到真实数据后要再验证一遍。
"""

import re
from dataclasses import dataclass, field

from doc_utils import split_text

DEFAULT_MAX_CHARS = 400  # bge-small-zh 输入上限 512 token，中文约一字一 token，留出余量

SECTION_TITLES = ("技术领域", "背景技术", "发明内容", "附图说明", "具体实施方式")
_SECTION_LINE = re.compile(r"^\s*[【\[]?\s*(" + "|".join(SECTION_TITLES) + r")\s*[】\]]?\s*$")
_DESC_HEADER_LINE = re.compile(r"^\s*说\s*明\s*书\s*$")
_PARA_MARK = re.compile(r"[\[【]\s*(\d{4})\s*[\]】]")
# 编号后面紧跟数字的是小数，不是权利要求编号（实际遇到：CN109192953B 首页摘要有一行以「1.8g/cm3」开头）
_CLAIM_START = re.compile(r"(?m)^\s*(\d{1,3})\s*[.．、]\s*(?!\d)(?=\S)")
_PARENT_REF = re.compile(
    # 「任一」不带「项」的写法来自真实专利 CN114314548B：「如权利要求1-3任一所述的……」
    r"(?:根据|如)权利要求\s*([\d\s、,，或和及至到~\-－]+?)\s*(?:中任一项|中任意一项|中的任一项|任一项|中任一|任一|所述)"
)
_SENTENCE_END = re.compile(r"(?<=[。；;！？])")


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


# ---------------- 工具函数 ----------------

def _join_lines(lines: list[str]) -> str:
    """PDF 提取的文本在句子中间也会换行。中文之间直接拼接，其它情况补一个空格。"""
    out = ""
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if out and out[-1].isascii() and line[0].isascii():
            out += " "
        out += line
    return out


def parse_parent_claims(claim_body: str) -> list[int]:
    """「根据权利要求1或2所述」→ [1, 2]；「根据权利要求1至3中任一项所述」→ [1, 2, 3]。"""
    m = _PARENT_REF.search(claim_body)
    if not m:
        return []
    spec = m.group(1)
    numbers: list[int] = []
    for part in re.split(r"[、,，或和及]", spec):
        part = part.strip()
        if not part:
            continue
        rng = re.split(r"\s*[至到~\-－]\s*", part)
        nums = [int(x) for x in rng if x.strip().isdigit()]
        if len(nums) == 2 and nums[0] <= nums[1]:
            numbers.extend(range(nums[0], nums[1] + 1))
        else:
            numbers.extend(nums)
    return sorted(set(numbers))


def _pack(pieces: list[str], max_chars: int, prefix: str = "") -> list[str]:
    """把若干小片段按顺序装进不超过 max_chars 的块里；每块都加上 prefix。"""
    budget = max(max_chars - len(prefix), 1)
    packs, cur = [], ""
    for piece in pieces:
        while len(piece) > budget:  # 单个片段本身就超长：硬切
            if cur:
                packs.append(cur)
                cur = ""
            packs.append(piece[:budget])
            piece = piece[budget:]
        if len(cur) + len(piece) > budget and cur:
            packs.append(cur)
            cur = ""
        cur += piece
    if cur:
        packs.append(cur)
    return [prefix + p for p in packs]


# ---------------- 权利要求书 ----------------

def _find_description_start(text: str) -> int:
    """说明书从哪里开始：「说明书」标题行、章节标题行、第一个段落号，取最早出现的位置。"""
    candidates = []
    first_para = _PARA_MARK.search(text)
    if first_para:
        candidates.append(first_para.start())
    offset = 0
    for line in text.splitlines(keepends=True):
        if _DESC_HEADER_LINE.match(line) or _SECTION_LINE.match(line):
            candidates.append(offset)
            break
        offset += len(line)
    return min(candidates) if candidates else len(text)


def _trim_claim_end(text: str, start: int, end: int, max_tail: int = 80) -> int:
    """权利要求以「。」结尾。最后一条权利要求和说明书之间，PDF 里常夹着说明书的发明名称
    （例如「钛、锆共掺杂碳包覆磷酸铁锂材料及其制备方法与应用」），会被误并进最后一条权利要求。
    最后一个「。」之后如果只剩一小段文字，就把它截掉。"""
    last = text.rfind("。", start, end)
    if last >= 0 and 0 < len(text[last + 1:end].strip()) <= max_tail:
        return last + 1
    return end


def _claim_starts(text: str, lo: int = 0, hi: int | None = None) -> list[tuple[int, int, int]]:
    """权利要求编号的位置 [(编号, 行首, 正文开始)]。

    只接受连续递增的编号，避免把正文里的普通数字当成权利要求编号。正常从 1 开始；
    扫描件 OCR 偶尔会漏掉权利要求 1 的第一行（实际遇到：CN102427130B），这时允许从 2 开始，
    但至少要连着 2、3 两条，才认为是权利要求。
    """
    hi = len(text) if hi is None else hi
    matches = list(_CLAIM_START.finditer(text, lo, hi))
    for first in (1, 2):
        starts, expected = [], first
        for m in matches:
            if int(m.group(1)) == expected:
                starts.append((expected, m.start(), m.end()))
                expected += 1
        if starts and (first == 1 or len(starts) >= 2):
            return starts
    return []


def _extract_claims(region: str) -> list[tuple[int, str]]:
    starts = _claim_starts(region)
    claims = []
    for i, (no, _, body_start) in enumerate(starts):
        end = starts[i + 1][1] if i + 1 < len(starts) else len(region)
        end = _trim_claim_end(region, body_start, end)
        body = _join_lines(region[body_start:end].splitlines())
        if body:
            claims.append((no, body))
    return claims


def _claim_chunks(claims: list[tuple[int, str]], max_chars: int) -> list[Chunk]:
    chunks = []
    for no, body in claims:
        meta = {"strategy": "structural", "section": "claims", "claim_no": no}
        parents = parse_parent_claims(body)
        if parents:
            meta["parent_claims"] = ",".join(map(str, parents))

        label = f"权利要求{no}："
        if len(label) + len(body) <= max_chars:
            chunks.append(Chunk(label + body, {**meta, "claim_part": 1}))
            continue

        # 超长权利要求：前序部分 + 按「；」拆开的特征组
        cut = body.find("其特征在于")
        if cut >= 0:
            preamble = body[: cut + len("其特征在于")] + "，"
            rest = body[cut + len("其特征在于"):].lstrip("，,：: ")
        else:
            preamble, rest = "", body
        preamble = preamble[: max_chars // 3]  # 前序部分本身太长时截断，给特征留出空间
        features = [f for f in re.split(r"(?<=[；;])", rest) if f]
        parts = _pack(features, max_chars, prefix=label + preamble)
        for k, part in enumerate(parts, start=1):
            chunks.append(Chunk(part, {**meta, "claim_part": k}))
    return chunks


# ---------------- 说明书 ----------------

def _extract_paragraphs(region: str) -> list[tuple[int, str, str]]:
    """返回 (段落号, 章节名, 段落文本)。章节标题行出现在段落之间，记下后从正文里去掉。"""
    marks = list(_PARA_MARK.finditer(region))
    section = "说明书"
    # 第一个段落号之前的章节标题（例如「技术领域」）
    for line in region[: marks[0].start()].splitlines() if marks else []:
        m = _SECTION_LINE.match(line)
        if m:
            section = m.group(1)

    paragraphs = []
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(region)
        body_lines, next_section = [], None
        for line in region[mark.end():end].splitlines():
            sm = _SECTION_LINE.match(line)
            if sm:
                next_section = sm.group(1)  # 标题属于下一个段落
            elif not _DESC_HEADER_LINE.match(line):
                body_lines.append(line)
        body = _join_lines(body_lines)
        if body:
            paragraphs.append((int(mark.group(1)), section, body))
        if next_section:
            section = next_section
    return paragraphs


def _paragraph_chunks(paragraphs: list[tuple[int, str, str]], max_chars: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    buf: list[tuple[int, str]] = []
    buf_section = None

    def flush():
        if buf:
            text = "".join(f"[{no:04d}]{body}" for no, body in buf)
            chunks.append(Chunk(text, {
                "strategy": "structural", "section": buf_section,
                "para_start": buf[0][0], "para_end": buf[-1][0],
            }))
            buf.clear()

    for no, section, body in paragraphs:
        tagged_len = len(body) + 6  # 每段前面加 "[0001]"
        if tagged_len > max_chars:
            flush()
            sentences = [s for s in _SENTENCE_END.split(body) if s]
            for part in _pack(sentences, max_chars, prefix=f"[{no:04d}]"):
                chunks.append(Chunk(part, {
                    "strategy": "structural", "section": section,
                    "para_start": no, "para_end": no,
                }))
            buf_section = None
            continue
        current_len = sum(len(b) + 6 for _, b in buf)
        if buf and (section != buf_section or current_len + tagged_len > max_chars):
            flush()
        buf_section = section
        buf.append((no, body))
    flush()
    return chunks


def extract_claims(text: str) -> list[tuple[int, str]]:
    """返回 [(权利要求编号, 权利要求正文)]，规则和切分完全一致。构建评估集时用来取权利要求 1。"""
    return _extract_claims(text[:_find_description_start(text)])


# ---------------- 评估用：原文中每个单元的位置 ----------------

def locate_units(text: str) -> dict[tuple[str, int], tuple[int, int]]:
    """原文中每条权利要求、每个说明书段落的位置 [start, end)。

    评估时用它判断「固定长度切出的块」覆盖了哪些段落：这种块没有段落号元数据，
    只能用它在原文中的位置去和段落的位置比对。识别规则和上面的切分完全一致。
    """
    units: dict[tuple[str, int], tuple[int, int]] = {}
    desc_start = _find_description_start(text)

    starts = [(no, s) for no, s, _ in _claim_starts(text, 0, desc_start)]
    for i, (no, s) in enumerate(starts):
        e = starts[i + 1][1] if i + 1 < len(starts) else desc_start
        units[("claim", no)] = (s, _trim_claim_end(text, s, e))

    marks = list(_PARA_MARK.finditer(text, desc_start))
    for i, m in enumerate(marks):
        e = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        units[("para", int(m.group(1)))] = (m.start(), e)
    return units


# ---------------- 入口 ----------------

def chunk_patent(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """按专利结构切分；识别不出任何结构时退回固定长度切分。"""
    desc_start = _find_description_start(text)
    claims = _extract_claims(text[:desc_start])
    paragraphs = _extract_paragraphs(text[desc_start:])

    if paragraphs:
        desc_chunks = _paragraph_chunks(paragraphs, max_chars)
    else:
        # 早年的 CN 说明书没有段落号 [0001]：按章节标题分段，章节内按句子装块。
        # 这样说明书内容不会丢；只是这些块没有段落号，只能用于文献级评估。
        desc_chunks = _section_sentence_chunks(text[desc_start:], max_chars)
    chunks = _claim_chunks(claims, max_chars) + desc_chunks
    if chunks:
        return chunks
    return chunk_fixed(text)


def _section_sentence_chunks(region: str, max_chars: int) -> list[Chunk]:
    """没有段落号时的兜底：按章节标题行分段，每段内按句子拼到 max_chars 以内。"""
    sections: list[tuple[str, list[str]]] = [("说明书", [])]
    for line in region.splitlines():
        m = _SECTION_LINE.match(line)
        if m:
            sections.append((m.group(1), []))
        elif not _DESC_HEADER_LINE.match(line):
            sections[-1][1].append(line)
    chunks = []
    for name, lines in sections:
        body = _join_lines(lines)
        if not body:
            continue
        sentences = [s for s in _SENTENCE_END.split(body) if s]
        for part in _pack(sentences, max_chars):
            chunks.append(Chunk(part, {"strategy": "structural", "section": name, "no_para_numbers": True}))
    return chunks


def chunk_fixed(text: str, chunk_size: int = 300, overlap: int = 50) -> list[Chunk]:
    return [Chunk(t, {"strategy": "fixed"}) for t in split_text(text, chunk_size, overlap)]


def chunk_document(text: str, doc_type: str) -> list[Chunk]:
    """处理任务的入口：专利走结构切分；审查意见的结构解析还没做，先用固定长度。"""
    if doc_type == "patent":
        return chunk_patent(text)
    return chunk_fixed(text)
