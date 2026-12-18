"""backend/core/retry.py 三层兜底机制单元测试。"""

import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core import retry as retry_module
from backend.core.exceptions import InvalidInputError, LLMAPIError
from backend.core.retry import AgentFallbackHandler, with_retry


@pytest.mark.asyncio
async def test_retry_succeeds_after_transient_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """第一层：可重试异常在重试后成功，共调用 3 次。"""
    monkeypatch.setattr(retry_module.asyncio, "sleep", AsyncMock())
    attempts = 0

    @with_retry(agent_type="qa")
    async def flaky_call() -> dict[str, str]:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise LLMAPIError("临时超时", agent_type="qa")
        return {"content": "回答成功"}

    res = await flaky_call()
    assert res == {"content": "回答成功"}
    assert attempts == 3
    print(f"\n[PASS] 第一层重试成功: 共尝试 {attempts} 次")


@pytest.mark.asyncio
async def test_non_retryable_error_raises_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    """不可重试异常应立即抛出，不触发重试。"""
    sleep_mock = AsyncMock()
    monkeypatch.setattr(retry_module.asyncio, "sleep", sleep_mock)
    attempts = 0

    @with_retry(agent_type="qa")
    async def bad_input_call() -> None:
        nonlocal attempts
        attempts += 1
        raise InvalidInputError("问题不能为空", agent_type="qa")

    with pytest.raises(InvalidInputError, match="问题不能为空"):
        await bad_input_call()

    assert attempts == 1
    sleep_mock.assert_not_awaited()
    print("\n[PASS] 不可重试异常立即抛出，未触发重试")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_type", "expected_key"),
    [
        ("qa", "content"),
        ("exam_code", "needs_teacher_review"),
        ("exam_subjective", "needs_teacher_review"),
        ("resume", "content"),
        ("interview", "content"),
    ],
)
async def test_agent_fallback_after_max_retries(
    monkeypatch: pytest.MonkeyPatch,
    agent_type: str,
    expected_key: str,
) -> None:
    """第二层：重试耗尽后触发对应 Agent 级降级策略。"""
    monkeypatch.setattr(retry_module.asyncio, "sleep", AsyncMock())

    @with_retry(agent_type=agent_type)
    async def always_fail() -> None:
        raise LLMAPIError("服务不可用", agent_type=agent_type)

    res = await always_fail()
    assert res["fallback_used"] is True
    assert expected_key in res
    print(f"\n[PASS] 第二层降级成功 ({agent_type}): {res}")


@pytest.mark.asyncio
async def test_system_fallback_when_no_agent_handler(monkeypatch: pytest.MonkeyPatch) -> None:
    """第三层：无专项降级策略或降级失败时，返回系统级兜底响应。"""
    monkeypatch.setattr(retry_module.asyncio, "sleep", AsyncMock())

    @with_retry(agent_type="exam")
    async def always_fail() -> None:
        raise ConnectionError("网络断开")

    res = await always_fail()
    assert res["fallback_used"] is True
    assert res["system_fallback"] is True
    assert "试卷批改服务暂时不可用" in res["content"]

    monkeypatch.setattr(
        AgentFallbackHandler,
        "handle",
        AsyncMock(side_effect=RuntimeError("降级也失败")),
    )

    @with_retry(agent_type="qa")
    async def qa_fail() -> None:
        raise TimeoutError("超时")

    res2 = await qa_fail()
    assert res2["system_fallback"] is True
    assert "智能问答服务暂时不可用" in res2["content"]
    print(f"\n[PASS] 第三层系统级兜底成功: {res2['content']}")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
