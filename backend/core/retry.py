"""三层兜底机制：自动重试 → Agent 级降级 → 系统级兜底。"""

import asyncio
from functools import wraps
from typing import Any, Callable, Optional

from backend.core.exceptions import (
    AuthenticationError,
    InvalidInputError,
    LLMAPIError,
    MilvusConnectionError,
)
from backend.core.logger import get_logger

logger = get_logger(__name__)

# 可重试异常：多为短暂故障（网络抖动、超时、连接中断）
RETRYABLE_ERRORS = (
    LLMAPIError,
    MilvusConnectionError,
    TimeoutError,
    ConnectionError,
)

# 不可重试异常：重试也不会变合法，应立即抛出
NON_RETRYABLE_ERRORS = (
    InvalidInputError,
    AuthenticationError,
)

MAX_RETRIES = 2             # 最多重试 2 次（加上首次共 3 次尝试）
RETRY_DELAYS = [1.0, 3.0]   # 第 1 次重试前等 1 秒，第 2 次前等 3 秒
TIMEOUT_PER_ATTEMPT = 30.0  # 单次调用超时上限（秒）


def with_retry(agent_type: str = "") -> Callable:
    """三层兜底装饰器工厂：自动重试 → Agent 级降级 → 系统级兜底。"""

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            # ── 第一层：自动重试 ──────────────────────────
            last_error: Optional[Exception] = None

            for attempt in range(MAX_RETRIES + 1):
                try:
                    result = await asyncio.wait_for(
                        func(*args, **kwargs),
                        timeout=TIMEOUT_PER_ATTEMPT,
                    )
                    if attempt > 0:
                        logger.info("retry.succeeded", agent_type=agent_type, attempt=attempt + 1)
                    return result

                except NON_RETRYABLE_ERRORS as e:
                    logger.warning("retry.non_retryable_error", agent_type=agent_type, error=str(e))
                    raise

                except Exception as e:
                    last_error = e
                    if attempt < MAX_RETRIES:
                        delay = RETRY_DELAYS[attempt]
                        logger.warning(
                            "retry.attempt_failed",
                            agent_type=agent_type,
                            attempt=attempt + 1,
                            max_retries=MAX_RETRIES,
                            delay=delay,
                            error=str(e),
                        )
                        await asyncio.sleep(delay)
                    else:
                        logger.error("retry.all_attempts_failed", agent_type=agent_type, error=str(e))

            # ── 第二层：Agent 级降级 ──────────────────────
            try:
                fallback_result = await AgentFallbackHandler.handle(
                    agent_type=agent_type,
                    original_error=last_error,  # type: ignore[arg-type]
                )
                logger.info("retry.fallback_succeeded", agent_type=agent_type)
                return fallback_result
            except Exception as fallback_error:
                logger.error("retry.fallback_failed", agent_type=agent_type, error=str(fallback_error))

            # ── 第三层：系统级兜底 ────────────────────────
            logger.error("retry.system_fallback", agent_type=agent_type, original_error=str(last_error))
            return _system_fallback_response(agent_type)

        return wrapper

    return decorator


class AgentFallbackHandler:
    """第二层降级：各 Agent 的专项降级策略。"""

    @classmethod
    async def handle(cls, agent_type: str, original_error: Exception) -> Any:
        """根据 agent_type 选择对应的降级策略。"""
        fallback_map = {
            "qa": cls._qa_fallback,
            "exam_code": cls._exam_code_fallback,
            "exam_subjective": cls._exam_subjective_fallback,
            "resume": cls._resume_fallback,
            "interview": cls._interview_fallback,
        }
        handler = fallback_map.get(agent_type)
        if handler:
            return await handler()
        raise original_error

    @classmethod
    async def _qa_fallback(cls) -> dict[str, Any]:
        """问答降级：跳过检索，返回友好提示。"""
        logger.info("fallback.qa_service_unavailable")
        return {
            "fallback_used": True,
            "content": "⚠️ 知识库检索暂时不可用，请稍后重试或直接联系教师提问。",
            "structured_output": None,
        }

    @classmethod
    async def _exam_code_fallback(cls) -> dict[str, Any]:
        """代码批改降级：标记需教师人工复核。"""
        logger.info("fallback.exam_code_basic")
        return {
            "fallback_used": True,
            "needs_teacher_review": True,
            "fallback_note": "代码评分服务暂时不可用，已标记为需教师人工复核。",
        }

    @classmethod
    async def _exam_subjective_fallback(cls) -> dict[str, Any]:
        """简答题批改降级：标记需教师人工批改。"""
        logger.info("fallback.exam_subjective_basic")
        return {
            "fallback_used": True,
            "needs_teacher_review": True,
            "fallback_note": "AI 评分服务暂时不可用，已标记为需教师人工批改。",
        }

    @classmethod
    async def _resume_fallback(cls) -> dict[str, Any]:
        """简历审查降级：返回基础反馈提示。"""
        logger.info("fallback.resume_service_unavailable")
        return {
            "fallback_used": True,
            "content": "简历审查服务暂时不可用，请稍后重试。如持续失败，请检查上传的 PDF 文件是否完整。",
            "structured_output": None,
        }

    @classmethod
    async def _interview_fallback(cls) -> dict[str, Any]:
        """面试降级：跳过深度分析，返回基础反馈。"""
        logger.info("fallback.interview_basic_feedback")
        return {
            "fallback_used": True,
            "content": "面试评估服务暂时不可用，已记录本次面试对话，请稍后查看报告。",
            "structured_output": None,
        }


def _system_fallback_response(agent_type: str) -> dict[str, Any]:
    """第三层：系统级兜底，保证用户始终能收到友好响应。"""
    messages = {
        "qa": "非常抱歉，智能问答服务暂时不可用，请稍后再试，或直接联系教师提问。",
        "exam": "非常抱歉，试卷批改服务暂时不可用，您的提交已保存，待服务恢复后将自动处理。",
        "resume": "非常抱歉，简历审查服务暂时不可用，请稍后重新上传。",
        "interview": "非常抱歉，模拟面试服务暂时不可用，请稍后重新开始。",
    }
    content = messages.get(agent_type, "服务暂时不可用，请稍后再试。")
    return {
        "messages": [],
        "content": content,
        "fallback_used": True,
        "system_fallback": True,
        "structured_output": None,
    }
