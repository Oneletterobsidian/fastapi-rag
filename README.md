# 专利文献检索问答服务（RAG）

面向专利实务的检索增强问答服务：上传中国专利文献，按权利要求和说明书段落号切分、向量检索，由大模型给出**带出处**（公开号 + 权利要求号 / 段落号）的回答；没有依据时拒答。

配套一套**检索评估工具**：标准答案取自中国授权专利首页的「(56)对比文件」（审查员实际引用的文献），用来量化比较不同切分方式和检索方案。

## 架构

```
            ┌──────────── docker compose ─────────────────────────────────┐
 客户端 ──▶ │ api (FastAPI)                                                │
            │  ├─ POST /documents/upload ─ 校验 → SHA-256 去重 → 写文档表 ──┼─▶ Redis 队列
            │  ├─ GET  /documents/{id}     状态以 PostgreSQL 为准           │        │
            │  └─ POST /chat ─ 检索（线程池）→ 拒答 / LLM（超时·重试·降级）│        ▼
            │                                                              │  worker (Celery)
            │ postgres 16 ◀── 文档、审查意见、认定条目、对话历史 ──────────┼── 抢占文档 → 解析 PDF
            │ chroma 1.5.9 ◀── 向量 + 元数据（公开号、权利要求号、段落号）─┼── 专利结构切分 → embedding
            └──────────────────────────────────────────────────────────────┘     → 幂等写入
```

| 模块 | 选型 |
|---|---|
| Web | FastAPI（异步路由；阻塞的 embedding / 检索放进线程池） |
| 关系库 | PostgreSQL 16 + SQLAlchemy 2，Alembic 管理迁移（本地测试可用 SQLite） |
| 任务队列 | Celery + Redis（`acks_late`、条件更新抢占、幂等写入） |
| 向量库 | Chroma（cosine） |
| Embedding | `BAAI/bge-small-zh-v1.5`（查询加 BGE 指令前缀，文档不加） |
| 大模型 | DeepSeek（OpenAI 兼容接口，`AsyncOpenAI`） |

## 主要设计

**专利结构切分**（`patent_chunker.py`）
- 权利要求一条一块，记录从属关系（「根据权利要求 1 至 3 中任一项」→ `1,2,3`）；超长权利要求按「；」拆成特征组，每组带前序部分。
- 说明书按段落号 `[0001]` 切，同章节内合并短段落、不跨章节；早年没有段落号的说明书按章节和句子切。
- PDF 文本清洗（`doc_utils.clean_pdf_text`）：页眉页脚、页码、被拆开的小数（`0 . 1`）、中文之间的多余空格。

**可靠的入库流程**（`main.py`、`tasks.py`）
- 边读边算 SHA-256，按内容去重；并发上传同一文件由唯一约束兜底。先提交数据库、再投递任务。
- Worker 开启 `acks_late`；用条件 `UPDATE … WHERE status='pending'` 抢占文档，处理中超时可重新抢占；chunk id 由文档 id 派生、先删后写，重复执行不会产生重复向量；失败时保留原文件，可通过 `POST /documents/{id}/retry` 重跑。

**问答**（`main.py`、`llm.py`、`retrieval.py`）
- 没有检索结果通过距离阈值时**直接拒答，不调用模型**。
- 只重试临时性错误（超时、429、5xx），指数退避加抖动、总时间预算；可配备用模型；模型不可用时**降级为返回检索到的原文和出处**，并把问题标记为失败保存。
- 回答附带 `citations`（公开号、权利要求号 / 段落号、距离），来源按相关度排序。

## 快速开始（Docker）

```powershell
copy .env.example .env      # 填入 DEEPSEEK_API_KEY 和 POSTGRES_PASSWORD
docker compose up -d --build
```

api 容器启动时自动执行 `alembic upgrade head`。打开 http://localhost:8000/docs 。

| 接口 | 说明 |
|---|---|
| `POST /documents/upload` | 上传 txt / pdf / docx（表单字段 `doc_type`、`publication_number` 可选），返回 202 和 `document_id`；重复内容返回 200 和 `duplicate=true` |
| `GET /documents/{id}` | 处理状态：pending / processing / done / failed |
| `POST /documents/{id}/retry` | 重跑失败的文档 |
| `POST /chat` | `{"question": ..., "session_id": ..., "use_rag": true}` |
| `GET / DELETE /history/{session_id}` | 对话历史 |

## 本地开发与测试

```powershell
python -m venv venv; venv\Scripts\activate
pip install -r requirements.txt
alembic upgrade head          # 默认使用 SQLite：./fastapi_learn.db
pytest                        # 单元测试：embedding、Chroma、LLM 都是 mock
```

在 PostgreSQL 上跑测试：设置 `DATABASE_URL=postgresql+psycopg://user:pass@127.0.0.1:5432/rag_test` 后运行 `pytest`。

## 检索评估

只评估检索层，不调用大模型（端到端「大模型当裁判」会掩盖检索失败：检索为空、模型凭常识编出的答案也可能被判对）。

```powershell
# 0. 扫描版老专利需要 OCR（可选依赖）
pip install -r requirements-ocr.txt

# 1. 整理数据：解析 PDF、提取首页「(56)对比文件」、检查解析质量、列出还缺哪些对比文件
python -m evaluation.build_dataset --pdf-dir data/raw_pdfs --out data

# 2. 对比实验：切分方式 {固定长度, 结构化} × 查询前缀 {加, 不加}
python -m evaluation.run_experiments --eval-set data/eval_set_doc.json
```

- **证据按原文位置标注**（公开号 + 段落号 / 权利要求号），与切分方式无关，同一套标注可以比较任意切分方式。
- 指标：Recall@k、Hit@k、Precision@k、MRR、平均上下文字数；文献级评估按文献内最相似的块排序，并排除查询专利自身。
- 每次结果都记录测试条件（git 提交、模型、语料规模、题目数）。
- 数据收集方法见 [`evaluation/COLLECTING.md`](evaluation/COLLECTING.md)，标注格式见 [`evaluation/README.md`](evaluation/README.md)。

### 实验结果（文献级，小规模试点）

**条件**：8 个查询专利（磷酸铁锂碳包覆，授权版权利要求 1 作查询）、39 篇文献（其中 19 篇扫描件经 OCR）、标准答案为首页「(56)对比文件」中的 26 篇 CN 文献；`bge-small-zh-v1.5`，numpy 精确余弦，查询专利自身排除；git `1216b14`。完整报告：[`evaluation/reports/2026-12-06-document-level.md`](evaluation/reports/2026-12-06-document-level.md)。

| 切分 | 查询前缀 | Hit@1 | Hit@3 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|---|
| 固定 300/50 | 加 | 5/8 | 6/8 | 0.490 | 0.562 | 0.737 |
| 结构化 | 加 | 3/8 | 6/8 | 0.427 | 0.594 | 0.605 |
| 固定 300/50 | 不加 | 5/8 | 6/8 | 0.427 | 0.594 | 0.737 |
| 结构化 | 不加 | 3/8 | 5/8 | 0.396 | 0.562 | 0.580 |
| 随机排序（期望） | — | ≈0.7/8 | — | — | ≈0.26 | — |

- 检索明显优于随机；**文献级任务上两种切分没有可区分的差异**（逐题多为排名差 1 位，8 道题不足以下结论）；BGE 查询前缀几乎没有影响。
- **距离阈值在同领域语料中失效**：相关文献最近距离 0.106–0.158，无关文献 0.089–0.159，完全重叠且远低于线上阈值 0.5。
- 结构化切分的预期优势在段落级定位（权利要求不被截断），本次没有段落级的真实标注。

## 已验证的工程结果

| 项 | 结果 | 条件 |
|---|---|---|
| 并发问答 | 3 个并发请求总耗时 3.05 s → 1.34 s | mock：embedding 同步 0.3 s、LLM 异步 1 s；修复前同条件（仅 LLM 1 s）3.05 s |
| 镜像体积 | 10.7 GB → 3.05 GB | `docker images` 未压缩大小；修复前 pip 把 CPU 版 torch 换成了 CUDA 版 |
| Worker 崩溃恢复 | SIGKILL 后任务自动恢复完成，601 块、无重复向量 | 合成大文档；可见性超时临时调为 60 s、超时抢占调为 1 分钟 |
| 并发抢占 | 30 轮 × 2 线程同时抢同一篇文档，每轮恰好 1 个成功 | PostgreSQL 16 |
| 测试 | 120+ 个单元测试，SQLite 和 PostgreSQL 上均通过 | embedding、Chroma、LLM 为 mock |

## 已知局限

- **没有用户认证**：`session_id` 由客户端传入，不同用户之间没有隔离。
- **多轮检索不看历史**：生成时带最近 10 条历史，但检索只用当前问题（没有 query 改写）。
- **数据库调用仍是同步的**：`/chat` 中的 SQLAlchemy 调用会短暂阻塞事件循环。
- **扫描版 PDF**：早年（约 2016 年前）的专利 PDF 没有文字层。离线评估用 OCR 兜底（`pip install -r requirements-ocr.txt`，RapidOCR，结果缓存在 `data/ocr_cache/`），OCR 有少量识别错误（如 `mol/L` → `mo1/L`）；线上服务的 Docker 镜像不含 OCR，上传扫描件会标记失败并说明原因。
- **没有流式输出**；读取超时 60 秒是占位值，未按实测耗时分布校准。
- **距离阈值 0.5 在专利库里基本不起作用**（评估中相关与无关文献的距离完全重叠，见上）：拒答逻辑需要换成重排序模型打分或相对阈值，尚未实现。
- 审查意见（`office_actions` 等表）目前只有表结构，解析尚未实现。

## 项目结构

```
├── main.py              # FastAPI 路由
├── llm.py               # 大模型调用：超时、重试、备用模型
├── retrieval.py         # 向量检索、阈值过滤、出处
├── tasks.py             # Celery 任务：抢占、切分、幂等写入
├── patent_chunker.py    # 专利结构切分
├── doc_utils.py         # 文档解析、PDF 清洗、固定长度切分
├── document_store.py    # 上传文件的存储约定（按哈希命名）
├── models.py            # 文档、审查意见、对比文件、认定条目
├── conversation.py      # 对话历史
├── database.py          # 引擎与会话
├── embedding_config.py  # 模型名与查询前缀（服务和评估共用）
├── rag_core.py          # embedding 模型与 Chroma 客户端
├── alembic/             # 数据库迁移
├── evaluation/          # 检索评估：数据构建、评估、对比实验
└── tests/
```

## License

MIT
