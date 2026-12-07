"""
llm.py

大模型调用：超时、重试、备用模型（第 1 天 D8、D10、D11）。

- 用 AsyncOpenAI：等待网络返回时让出事件循环，其它请求可以继续处理（D8）。
- SDK 自带重试（默认 2 次）和 600 秒读取超时，这里关掉 SDK 的重试、自己控制，
  否则两层重试叠加，实际次数会翻倍。
- 只重试临时性错误：超时、连接失败、429、5xx。400 / 401 / 403 这类再试也没用。
- 指数退避 + 随机抖动；429 带 Retry-After 时按它等；整个调用有总时间预算。
- 返回空内容视为失败，交给上层降级，不会把 None 写进数据库（D11）。
"""

import asyncio
import logging
import os
import random
import time

import httpx
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

logger = logging.getLogger("rag.llm")

RETRYABLE_ERRORS = (APITimeoutError, APIConnectionError, RateLimitError, InternalServerError)


class LLMUnavailable(Exception):
    """主模型和备用模型都失败了。"""


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def make_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        # 连接超时短：正常建连是毫秒级，几秒连不上就该快速失败。
        # 读取超时 60 秒是占位值，要用实测耗时的 P99 来校准（第 3 天）
        timeout=httpx.Timeout(
            connect=_env_float("LLM_CONNECT_TIMEOUT", 5.0),
            read=_env_float("LLM_READ_TIMEOUT", 60.0),
            write=10.0,
            pool=5.0,
        ),
        max_retries=0,
    )


client = make_client()


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    value = response.headers.get("retry-after") if response is not None else None
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _backoff(attempt: int, base: float = 0.5, cap: float = 8.0) -> float:
    """第 n 次重试前等待 base * 2^n 秒（上限 cap），再加一点随机抖动，避免大量请求同时重试。"""
    delay = min(cap, base * (2 ** attempt))
    return delay + random.uniform(0, delay)


async def _complete_once(model: str, messages: list[dict]) -> str:
    resp = await client.chat.completions.create(model=model, messages=messages)
    content = resp.choices[0].message.content if resp.choices else None
    if not content or not content.strip():
        raise ValueError("模型返回了空内容")
    return content


async def _complete_with_retries(model: str, messages: list[dict], deadline: float) -> str:
    max_retries = int(os.getenv("LLM_MAX_RETRIES", "2"))
    attempt = 0
    while True:
        try:
            return await _complete_once(model, messages)
        except RETRYABLE_ERRORS as exc:
            wait = _retry_after_seconds(exc) or _backoff(attempt)
            if attempt >= max_retries or time.monotonic() + wait > deadline:
                raise
            logger.warning("LLM %s 调用失败（%s），%.1f 秒后第 %d 次重试",
                           model, type(exc).__name__, wait, attempt + 1)
            await asyncio.sleep(wait)
            attempt += 1


async def complete(messages: list[dict]) -> tuple[str, str]:
    """返回 (回答, 实际使用的模型)。主模型失败后试备用模型；都失败抛 LLMUnavailable。"""
    deadline = time.monotonic() + _env_float("LLM_TOTAL_BUDGET", 90.0)
    models = [os.getenv("LLM_MODEL", "deepseek-v4-flash")]
    fallback = os.getenv("LLM_FALLBACK_MODEL")
    if fallback:
        models.append(fallback)

    last_error: Exception | None = None
    for model in models:
        try:
            return await _complete_with_retries(model, messages, deadline), model
        except Exception as exc:  # 不可重试的错误、重试用尽、空内容：换下一个模型
            last_error = exc
            logger.error("LLM %s 不可用：%s: %s", model, type(exc).__name__, exc)
    raise LLMUnavailable(str(last_error)) from last_error
