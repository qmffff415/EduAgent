"""backend/core/llm_factory.py 单元测试与本地 vLLM 联调。"""

import sys
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import settings
from backend.core.llm_factory import _AGENT_MODEL_ROUTING, get_llm, get_structured_llm


class IntentResult(BaseModel):
    """用于测试结构化输出的 Pydantic 模型。"""

    intent: str = Field(description="识别出的意图类别，例如 qa、exam、resume、interview")
    confidence: float = Field(description="置信度，0 到 1 之间")


def _vllm_available() -> bool:
    root = settings.LLM_BASE_URL.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    try:
        return httpx.get(f"{root}/health", timeout=2.0).status_code == 200
    except httpx.HTTPError:
        return False


def test_agent_routing_and_cache() -> None:
    """验证各业务 Agent 路由配置、未知类型兜底以及实例缓存。"""
    expected_keys = {
        "qa",
        "exam_subjective",
        "exam_code",
        "resume",
        "interview",
        "intent",
        "summarize",
    }
    assert set(_AGENT_MODEL_ROUTING.keys()) == expected_keys

    llm1 = get_llm("qa")
    llm2 = get_llm("qa")
    llm_unknown = get_llm("unknown_agent")
    assert llm1 is llm2
    assert llm1.model_name == settings.LLM_MODEL
    assert llm_unknown.model_name == settings.LLM_MODEL

    s1 = get_structured_llm("intent", IntentResult)
    s2 = get_structured_llm("intent", IntentResult)
    assert s1 is s2
    print(f"\n[PASS] 路由与缓存校验通过: model={llm1.model_name}")


def test_live_free_text_and_structured_call() -> None:
    """若本地 vLLM 服务在线，验证自由文本对话与结构化输出。"""
    if not _vllm_available():
        pytest.skip("本地 vLLM 服务未启动，跳过在线推理测试")

    llm = get_llm("qa", enable_thinking=False, max_tokens=128)
    resp = llm.invoke("用一句话解释什么是 FastAPI。")
    assert isinstance(resp.content, str) and len(resp.content.strip()) > 0
    print(f"\n[PASS] 自由文本调用成功: {resp.content.strip()}")

    structured_llm = get_structured_llm("intent", IntentResult, max_tokens=256)
    result = structured_llm.invoke("请帮我批改这份 Python 试卷，意图是 exam，置信度 0.95。")
    assert isinstance(result, IntentResult)
    assert isinstance(result.intent, str) and len(result.intent) > 0
    print(f"\n[PASS] 结构化输出成功: {result}")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
