"""backend/core/exceptions.py 单元测试。"""

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.exceptions import (
    AgentExecutionError,
    AuthenticationError,
    EduAgentBaseError,
    FileParseError,
    IntentRouteError,
    InvalidInputError,
    LLMAPIError,
    MilvusConnectionError,
    PipelineError,
)

ALL_SUBCLASSES = [
    LLMAPIError,
    AgentExecutionError,
    PipelineError,
    IntentRouteError,
    MilvusConnectionError,
    FileParseError,
    InvalidInputError,
    AuthenticationError,
]


def test_base_error_defaults_and_attributes() -> None:
    """验证 EduAgentBaseError 默认参数与上下文属性。"""
    err_default = EduAgentBaseError("基础异常")
    assert str(err_default) == "基础异常"
    assert err_default.agent_type == ""
    assert err_default.details == {}

    err_custom = EduAgentBaseError(
        "执行超时",
        agent_type="qa",
        details={"timeout": 30, "attempt": 2},
    )
    assert str(err_custom) == "执行超时"
    assert err_custom.agent_type == "qa"
    assert err_custom.details == {"timeout": 30, "attempt": 2}
    print(f"\n[PASS] 基类属性校验通过: agent_type={err_custom.agent_type}, details={err_custom.details}")


@pytest.mark.parametrize("exc_cls", ALL_SUBCLASSES)
def test_all_subclasses_caught_by_base(exc_cls: type[EduAgentBaseError]) -> None:
    """验证所有自定义异常都能被 EduAgentBaseError 统一捕获。"""
    with pytest.raises(EduAgentBaseError) as exc_info:
        raise exc_cls(
            f"{exc_cls.__name__} 触发",
            agent_type="exam",
            details={"code": 500},
        )

    caught = exc_info.value
    assert isinstance(caught, exc_cls)
    assert isinstance(caught, EduAgentBaseError)
    assert caught.agent_type == "exam"
    assert caught.details == {"code": 500}
    print(f"\n[PASS] 统一捕获成功: {exc_cls.__name__}")


def test_retryable_vs_non_retryable_classification() -> None:
    """验证可重试异常与不可重试异常可按类型区分处理。"""
    retryable_types = (LLMAPIError, MilvusConnectionError)
    non_retryable_types = (InvalidInputError, AuthenticationError)

    with pytest.raises(retryable_types):
        raise LLMAPIError("限流", agent_type="interview", details={"status": 429})

    with pytest.raises(non_retryable_types):
        raise InvalidInputError("参数为空", agent_type="resume")

    print("\n[PASS] 可重试 / 不可重试异常分类捕获通过")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
