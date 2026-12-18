"""大模型工厂模块：按 Agent 类型路由模型、带缓存、统一配置。

对外提供两个入口：
1. `get_llm(agent_type)`：获取普通 `ChatOpenAI` 实例，用于自由文本对话。
2. `get_structured_llm(agent_type, schema)`：获取绑定 Pydantic 结构的模型，调用后直接返回结构化对象。
"""

from __future__ import annotations

from functools import lru_cache
from typing import TypeVar

from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from backend.config import settings

T = TypeVar("T", bound=BaseModel)

# 各业务 Agent 类型到模型名称的路由表（统一使用本地 vLLM 部署的模型）
_AGENT_MODEL_ROUTING: dict[str, str] = {
    "qa": settings.LLM_MODEL,               # 智能问答
    "exam_subjective": settings.LLM_MODEL,  # 试卷-简答题批改
    "exam_code": settings.LLM_MODEL,        # 试卷-代码题批改
    "resume": settings.LLM_MODEL,           # 简历审查
    "interview": settings.LLM_MODEL,        # 模拟面试
    "intent": settings.LLM_MODEL,           # 意图识别
    "summarize": settings.LLM_MODEL,        # 对话摘要压缩
}


def _resolve_model(agent_type: str) -> str:
    """根据 agent_type 解析目标模型名称，未命中路由表时回退到默认模型。"""
    return _AGENT_MODEL_ROUTING.get(agent_type, settings.LLM_MODEL)


@lru_cache(maxsize=32)
def get_llm(
    agent_type: str = "qa",
    temperature: float | None = None,
    max_tokens: int | None = None,
    enable_thinking: bool | None = None,
) -> ChatOpenAI:
    """获取普通对话模型实例（带缓存），用于自由文本对话。"""
    thinking = settings.LLM_ENABLE_THINKING if enable_thinking is None else enable_thinking
    return ChatOpenAI(
        model=_resolve_model(agent_type),
        base_url=settings.LLM_BASE_URL,
        api_key=settings.LLM_API_KEY,
        temperature=settings.LLM_TEMPERATURE if temperature is None else temperature,
        max_tokens=settings.LLM_MAX_TOKENS if max_tokens is None else max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": thinking}},
    )


@lru_cache(maxsize=64)
def get_structured_llm(
    agent_type: str,
    schema: type[T],
    temperature: float | None = None,
    max_tokens: int | None = None,
    enable_thinking: bool | None = False,
) -> Runnable:
    """获取绑定了 Pydantic 结构的模型（带缓存），调用后直接返回结构化对象。"""
    base_llm = get_llm(
        agent_type=agent_type,
        temperature=temperature,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
    )
    return base_llm.with_structured_output(schema)
