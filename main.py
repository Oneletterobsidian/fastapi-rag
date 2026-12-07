import asyncio
import hashlib
import logging
import os
import time
import uuid

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

# === 应用启动时加载 .env（必须在导入 llm 之前，llm 模块会读取 API key）===
load_dotenv()

import llm  # noqa: E402
from conversation import Conversation  # noqa: E402
from database import get_db  # noqa: E402
from document_store import ALLOWED_SUFFIXES, file_suffix, stored_path, upload_dir  # noqa: E402
from models import Document  # noqa: E402
from retrieval import Hit, ordered_sources, retrieve  # noqa: E402

# Celery 异步任务，用于文档上传的后台处理
from tasks import process_document_task  # noqa: E402

# 表结构由 Alembic 管理（alembic/versions/），不再在启动时 create_all：
# create_all 只会建出不存在的表，已有的表改了字段它不会处理（D31）。
# Docker 部署时容器启动前会先执行 `alembic upgrade head`（见 Dockerfile 的 CMD）。

# 用 logging 代替 print，日志里不写 emoji：中文 Windows 上 stdout 被重定向时是 GBK 编码，
# print emoji 会抛 UnicodeEncodeError，导致每个请求都 500（D13）
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("rag.api")

app = FastAPI()

# CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 性能监控中间件
@app.middleware("http")
async def log_request_time(request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start
    logger.info("%s %s %d %.3fs", request.method, request.url.path, response.status_code, duration)
    response.headers["X-Process-Time"] = f"{duration:.3f}"
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """捕获所有未处理的异常：完整堆栈写日志，响应里不暴露内部异常类型（D17）。"""
    logger.exception("未处理异常: %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "服务器内部错误"})


# === 请求和响应的 Pydantic 模型 ===
class ChatRequest(BaseModel):
    question: str
    session_id: str = "default"   # 会话 ID，不传则用 default（D12：没有用户隔离，已知问题）
    use_rag: bool = True


class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = []        # 来源文件名，按相关度排序、去重
    citations: list[dict] = []     # 每个片段的出处：公开号、权利要求号、段落号、距离
    session_id: str = ""
    degraded: bool = False         # True 表示模型不可用，返回的是检索到的原文


HISTORY_LIMIT = 10

NO_CONTEXT_ANSWER = (
    "未在已上传的文档中检索到与该问题相关的内容，无法回答。"
    "请确认相关专利或审查意见已经上传，或者换一种问法。"
)

SYSTEM_PROMPT = (
    "你是专利文献问答助手。只能依据下面提供的片段回答，不得使用片段以外的知识。"
    "回答时用「[片段N]」标明依据；片段中没有的信息，明确说明「现有资料中没有相关信息」，不要编造。"
)


def _load_history(db: Session, session_id: str) -> list[dict]:
    """最近 10 条成功的消息。失败的轮次（只有问题、没有回答）不放进上下文。"""
    rows = (
        db.query(Conversation)
        .filter(Conversation.session_id == session_id, Conversation.status == "ok")
        .order_by(Conversation.id.desc())
        .limit(HISTORY_LIMIT)
        .all()
    )
    return [{"role": r.role, "content": r.content} for r in reversed(rows)]


def _format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[片段{i}]（{h.label}）{h.text}" for i, h in enumerate(hits, start=1))


def _degraded_answer(hits: list[Hit]) -> str:
    """模型不可用时的降级：直接返回检索到的原文和出处，用户至少能拿到可以核对的依据。"""
    body = "\n\n".join(f"【{h.label}】{h.text}" for h in hits)
    return f"大模型暂时不可用，以下是检索到的相关原文，供你直接核对：\n\n{body}"


def _save_turn(db: Session, req: "ChatRequest", answer: str | None, hits: list[Hit]) -> None:
    """answer 为 None 表示这一轮失败：只保存问题并标记 failed（D10），不写入空回答（D11）。"""
    if answer is None:
        db.add(Conversation(session_id=req.session_id, role="user", content=req.question, status="failed"))
    else:
        db.add(Conversation(session_id=req.session_id, role="user", content=req.question))
        db.add(Conversation(
            session_id=req.session_id, role="assistant", content=answer,
            sources=[h.citation() for h in hits] or None,
        ))
    db.commit()


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, db: Session = Depends(get_db)):
    history = _load_history(db, req.session_id)

    # 1. 检索：embedding 是 CPU 计算、Chroma 是 HTTP 请求，都是阻塞调用，放进线程池（D8）
    hits: list[Hit] = []
    if req.use_rag:
        hits = await asyncio.to_thread(retrieve, req.question)
        if not hits:
            # D14：没有依据就拒答，不调用模型，也不让它用通用知识发挥
            _save_turn(db, req, NO_CONTEXT_ANSWER, hits)
            return ChatResponse(answer=NO_CONTEXT_ANSWER, session_id=req.session_id)

    # 2. 拼 messages
    system = SYSTEM_PROMPT + "\n\n" + _format_context(hits) if hits else "你是一个专业的问答助手，回答简洁准确。"
    messages = [{"role": "system", "content": system}, *history, {"role": "user", "content": req.question}]

    # 3. 调用模型：超时、重试、备用模型都在 llm.complete 里
    try:
        answer, _model = await llm.complete(messages)
    except llm.LLMUnavailable:
        _save_turn(db, req, None, hits)
        if hits:  # 降级：返回检索到的原文
            return ChatResponse(
                answer=_degraded_answer(hits), sources=ordered_sources(hits),
                citations=[h.citation() for h in hits], session_id=req.session_id, degraded=True,
            )
        raise HTTPException(status_code=503, detail="大模型暂时不可用，你的问题已保存，请稍后重试")

    _save_turn(db, req, answer, hits)
    return ChatResponse(
        answer=answer, sources=ordered_sources(hits),
        citations=[h.citation() for h in hits], session_id=req.session_id,
    )


# 查看对话历史接口
@app.get("/history/{session_id}")
def get_history(session_id: str, db: Session = Depends(get_db)):
    records = (
        db.query(Conversation)
        .filter(Conversation.session_id == session_id)
        .order_by(Conversation.id)
        .all()
    )
    return [
        {"role": r.role, "content": r.content, "time": r.created_at, "status": r.status, "sources": r.sources}
        for r in records
    ]


# 清空某会话历史
@app.delete("/history/{session_id}")
def clear_history(session_id: str, db: Session = Depends(get_db)):
    db.query(Conversation).filter(Conversation.session_id == session_id).delete()
    db.commit()
    return {"message": f"会话 {session_id} 历史已清空"}


def max_upload_bytes() -> int:
    return int(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024


def _document_view(doc: Document, **extra) -> dict:
    return {
        "document_id": doc.id,
        "status": doc.status,
        "doc_type": doc.doc_type,
        "publication_number": doc.publication_number,
        "filename": doc.original_filename,
        "chunk_count": doc.chunk_count,
        "error_message": doc.error_message,
        **extra,
    }


def _dispatch(doc: Document, db: Session) -> None:
    """投递处理任务。队列不可用时把文档标为失败，而不是让它永远停在 pending。"""
    try:
        process_document_task.delay(doc.id)
    except Exception as exc:
        doc.status = "failed"
        doc.error_message = f"任务队列不可用：{type(exc).__name__}"
        db.commit()
        raise HTTPException(status_code=503, detail="任务队列暂时不可用，请稍后重试")


@app.post("/documents/upload", status_code=202)
async def upload_document(
    response: Response,
    file: UploadFile = File(...),
    doc_type: str = Form("patent"),
    publication_number: str | None = Form(None),
    db: Session = Depends(get_db),
):
    """
    上传接口：校验 → 边读边算哈希并限制大小 → 按哈希去重 → 写文档表 → 投递任务。
    立刻返回 document_id（202 Accepted），处理进度用 GET /documents/{document_id} 查询。
    """
    # 1. 校验
    suffix = file_suffix(file.filename)
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=400, detail="只支持 .txt / .pdf / .docx")
    if doc_type not in ("patent", "office_action"):
        raise HTTPException(status_code=400, detail="doc_type 只能是 patent 或 office_action")

    # 2. 分块读取，同时计算 SHA-256；超过上限立即停止（D24）
    #    注意：请求体在进入这个函数之前已经被框架接收；真正在入口挡住大请求，
    #    要靠反向代理或服务器的请求体大小限制。这里防止的是把整个文件读进内存。
    os.makedirs(upload_dir(), exist_ok=True)
    tmp_path = os.path.join(upload_dir(), f".incoming-{uuid.uuid4().hex}{suffix}")
    hasher = hashlib.sha256()
    size = 0
    limit = max_upload_bytes()
    try:
        with open(tmp_path, "wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(
                        status_code=413, detail=f"文件超过 {limit // (1024 * 1024)} MB 上限"
                    )
                hasher.update(chunk)
                out.write(chunk)
    except BaseException:
        os.remove(tmp_path)
        raise
    if size == 0:
        os.remove(tmp_path)
        raise HTTPException(status_code=400, detail="文件为空")
    sha256 = hasher.hexdigest()

    # 3. 按内容哈希去重（D19）：字节完全相同的文件直接返回已有记录
    existing = db.query(Document).filter_by(content_sha256=sha256).one_or_none()
    if existing is not None:
        os.remove(tmp_path)
        response.status_code = 200
        return _document_view(existing, duplicate=True)

    # 4. 写文档表。并发上传同一文件时，两个请求都可能查不到 → 都去插入，
    #    由唯一约束兜底：后插入的那个失败，回滚后返回已存在的记录
    doc = Document(
        doc_type=doc_type,
        publication_number=publication_number or None,
        content_sha256=sha256,
        original_filename=file.filename,
        status="pending",
    )
    db.add(doc)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        os.remove(tmp_path)
        same_content = db.query(Document).filter_by(content_sha256=sha256).one_or_none()
        if same_content is not None:
            response.status_code = 200
            return _document_view(same_content, duplicate=True)
        # 内容不同但公开号相同：同一公开号的新版本，替换逻辑尚未实现
        raise HTTPException(status_code=409, detail=f"公开号 {publication_number} 已存在")

    # 5. 按哈希命名保存（内容寻址），任务重跑时总能找到这份文件
    os.replace(tmp_path, stored_path(sha256, file.filename))

    # 6. 先提交数据库、再投递任务：否则 worker 可能比提交更快，查不到这条记录
    _dispatch(doc, db)
    return _document_view(doc, duplicate=False)


@app.get("/documents/{document_id}")
def get_document(document_id: int, db: Session = Depends(get_db)):
    """查询文档处理状态。状态以数据库为准；不存在的 id 返回 404（D23）。"""
    doc = db.get(Document, document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    return _document_view(doc)


@app.post("/documents/{document_id}/retry", status_code=202)
def retry_document(document_id: int, db: Session = Depends(get_db)):
    """重新处理失败的文档（D21：失败时文件被保留，所以可以重跑）。"""
    doc = db.get(Document, document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="文档不存在")
    if doc.status != "failed":
        raise HTTPException(status_code=409, detail=f"只有失败的文档可以重试，当前状态：{doc.status}")
    if not os.path.exists(stored_path(doc.content_sha256, doc.original_filename)):
        raise HTTPException(status_code=409, detail="原始文件已不存在，请重新上传")
    doc.status = "pending"
    doc.error_message = None
    db.commit()
    _dispatch(doc, db)
    return _document_view(doc)


@app.get("/")
def read_root():
    return {"message": "RAG 文档问答系统 API"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
