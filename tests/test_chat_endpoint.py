"""
test_chat_endpoint.py

测试 POST /chat（第 2 天第 5 步改造后的版本）。

- embedding 模型和 Chroma 集合是 conftest.py 里的假对象，这里配置它们的返回值。
- 大模型客户端 llm.client 是 AsyncOpenAI，用 AsyncMock 替换 chat.completions.create。
- 重试的等待时间被替换成 0，测试不会真的 sleep。
"""

from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest

import llm
from conversation import Conversation

REQ = httpx.Request("POST", "https://api.example.test/chat/completions")


def _reply(text):
    return MagicMock(choices=[MagicMock(message=MagicMock(content=text))])


def _rate_limited():
    return openai.RateLimitError("rate limited", response=httpx.Response(429, request=REQ), body=None)


def _server_error():
    return openai.InternalServerError("boom", response=httpx.Response(500, request=REQ), body=None)


def _bad_request():
    return openai.BadRequestError("bad", response=httpx.Response(400, request=REQ), body=None)


@pytest.fixture
def llm_create(monkeypatch):
    create = AsyncMock(return_value=_reply("默认回答"))
    monkeypatch.setattr(llm.client.chat.completions, "create", create)
    monkeypatch.setattr(llm, "_backoff", lambda attempt: 0)
    monkeypatch.delenv("LLM_FALLBACK_MODEL", raising=False)
    return create


@pytest.fixture
def kb(mock_collection, mock_embed_model):
    """配置知识库的检索结果：kb([(文本, 元数据, 距离), ...])"""
    mock_embed_model.encode.return_value.tolist.return_value = [0.1, 0.2, 0.3]

    def configure(rows):
        mock_collection.query.return_value = {
            "documents": [[r[0] for r in rows]],
            "metadatas": [[r[1] for r in rows]],
            "distances": [[r[2] for r in rows]],
        }
    configure([])
    return configure


def _rows(db_session, session_id):
    return (
        db_session.query(Conversation).filter_by(session_id=session_id)
        .order_by(Conversation.id).all()
    )


def _system_prompt(llm_create):
    return llm_create.call_args.kwargs["messages"][0]["content"]


CLAIM = ("权利要求1：一种正极材料……", {"source": "CN1.txt", "publication_number": "CN112345678A",
                                     "section": "claims", "claim_no": 1, "document_id": 7}, 0.21)
PARA = ("[0035]碳层厚度为2-5nm……", {"source": "CN9.txt", "publication_number": "CN109999999A",
                                 "section": "具体实施方式", "para_start": 35, "para_end": 37}, 0.33)


# ---------------- 拒答（D14） ----------------

def test_empty_knowledge_base_refuses_without_calling_llm(client, kb, llm_create, db_session):
    resp = client.post("/chat", json={"question": "权利要求1是什么", "session_id": "c1"})

    assert resp.status_code == 200
    assert "未在已上传的文档中检索到" in resp.json()["answer"]
    assert resp.json()["sources"] == []
    llm_create.assert_not_called()
    assert [r.role for r in _rows(db_session, "c1")] == ["user", "assistant"]


def test_low_relevance_results_are_not_sent_to_llm(client, kb, llm_create):
    kb([("完全不相关的内容", {"source": "x.txt"}, 0.9)])
    resp = client.post("/chat", json={"question": "随便问问", "session_id": "c2"})
    assert "未在已上传的文档中检索到" in resp.json()["answer"]
    llm_create.assert_not_called()


def test_distance_exactly_at_threshold_is_filtered(client, kb, llm_create):
    kb([("边界内容", {"source": "x.txt"}, 0.5)])
    client.post("/chat", json={"question": "q", "session_id": "c3"})
    llm_create.assert_not_called()


def test_only_results_under_threshold_reach_the_prompt(client, kb, llm_create):
    """原来的测试只断言 sources 为空，没检查 prompt（D32）。这里直接检查发给模型的内容"""
    kb([CLAIM, ("无关片段XYZ", {"source": "far.txt"}, 0.8)])
    client.post("/chat", json={"question": "权利要求1的特征", "session_id": "c4"})

    prompt = _system_prompt(llm_create)
    assert "一种正极材料" in prompt
    assert "无关片段XYZ" not in prompt


# ---------------- 正常回答与出处（D16） ----------------

def test_answer_with_ordered_sources_and_citations(client, kb, llm_create):
    # 故意让 Chroma 返回的顺序和距离顺序不一致
    kb([PARA, CLAIM])
    llm_create.return_value = _reply("根据[片段1]……")

    data = client.post("/chat", json={"question": "碳层厚度", "session_id": "c5"}).json()

    assert data["answer"] == "根据[片段1]……"
    assert data["degraded"] is False
    assert data["sources"] == ["CN1.txt", "CN9.txt"]          # 按距离排序，不再随机
    assert [c["label"] for c in data["citations"]] == [
        "CN112345678A 权利要求1", "CN109999999A [0035]-[0037]",
    ]
    prompt = _system_prompt(llm_create)
    assert "[片段1]（CN112345678A 权利要求1）" in prompt


def test_citations_are_saved_with_the_answer(client, kb, llm_create, db_session):
    kb([CLAIM])
    client.post("/chat", json={"question": "q", "session_id": "c6"})
    assistant = _rows(db_session, "c6")[1]
    assert assistant.status == "ok"
    assert assistant.sources[0]["claim_no"] == 1


def test_history_is_sent_in_order_and_excludes_failed_turns(client, kb, llm_create, db_session):
    db_session.add_all([
        Conversation(session_id="c7", role="user", content="第一问"),
        Conversation(session_id="c7", role="assistant", content="第一答"),
        Conversation(session_id="c7", role="user", content="失败的问题", status="failed"),
    ])
    db_session.commit()
    kb([CLAIM])

    client.post("/chat", json={"question": "第二问", "session_id": "c7"})

    contents = [m["content"] for m in llm_create.call_args.kwargs["messages"][1:]]
    assert contents == ["第一问", "第一答", "第二问"]


def test_use_rag_false_skips_retrieval(client, kb, llm_create, mock_collection):
    resp = client.post("/chat", json={"question": "你好", "session_id": "c8", "use_rag": False})
    assert resp.json()["answer"] == "默认回答"
    mock_collection.query.assert_not_called()


# ---------------- 重试（D10） ----------------

def test_retryable_error_is_retried_then_succeeds(client, kb, llm_create):
    kb([CLAIM])
    llm_create.side_effect = [_rate_limited(), _server_error(), _reply("第三次成功")]

    resp = client.post("/chat", json={"question": "q", "session_id": "r1"})

    assert resp.json()["answer"] == "第三次成功"
    assert llm_create.call_count == 3


def test_non_retryable_error_is_not_retried(client, kb, llm_create):
    kb([CLAIM])
    llm_create.side_effect = _bad_request()
    resp = client.post("/chat", json={"question": "q", "session_id": "r2"})
    assert llm_create.call_count == 1
    assert resp.json()["degraded"] is True


def test_retries_stop_after_limit(client, kb, llm_create, monkeypatch):
    monkeypatch.setenv("LLM_MAX_RETRIES", "2")
    kb([CLAIM])
    llm_create.side_effect = openai.APITimeoutError(request=REQ)
    client.post("/chat", json={"question": "q", "session_id": "r3"})
    assert llm_create.call_count == 3   # 1 次 + 2 次重试


def test_fallback_model_used_when_primary_fails(client, kb, llm_create, monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK_MODEL", "backup-model")
    kb([CLAIM])
    llm_create.side_effect = [_bad_request(), _reply("备用模型的回答")]

    resp = client.post("/chat", json={"question": "q", "session_id": "r4"})

    assert resp.json()["answer"] == "备用模型的回答"
    assert llm_create.call_args.kwargs["model"] == "backup-model"


# ---------------- 降级（D10、D11） ----------------

def test_llm_down_with_context_returns_retrieved_text(client, kb, llm_create, db_session):
    kb([CLAIM])
    llm_create.side_effect = _bad_request()

    data = client.post("/chat", json={"question": "权利要求1", "session_id": "d1"}).json()

    assert data["degraded"] is True
    assert "大模型暂时不可用" in data["answer"]
    assert "【CN112345678A 权利要求1】" in data["answer"]
    rows = _rows(db_session, "d1")
    assert [(r.role, r.status) for r in rows] == [("user", "failed")]   # 问题保存了，标记失败


def test_llm_down_without_rag_returns_503_and_keeps_question(client, kb, llm_create, db_session):
    llm_create.side_effect = _bad_request()
    resp = client.post("/chat", json={"question": "你好", "session_id": "d2", "use_rag": False})
    assert resp.status_code == 503
    assert [(r.role, r.status) for r in _rows(db_session, "d2")] == [("user", "failed")]


def test_empty_llm_content_is_not_saved_as_answer(client, kb, llm_create, db_session):
    """D11：原来 content=None 会先写进数据库，再返回 500"""
    kb([CLAIM])
    llm_create.return_value = _reply(None)

    resp = client.post("/chat", json={"question": "q", "session_id": "d3"})

    assert resp.status_code == 200 and resp.json()["degraded"] is True
    assert all(r.content is not None for r in _rows(db_session, "d3"))


def test_default_session_id_when_not_provided(client, kb, llm_create):
    resp = client.post("/chat", json={"question": "问题"})
    assert resp.json()["session_id"] == "default"
