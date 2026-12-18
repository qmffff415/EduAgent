"""本地 vLLM (Qwen3-4B-AWQ) 客户端模块。"""

from backend.llm.client import LLMConfig, LLMResponse, LocalLLMClient

__all__ = ["LLMConfig", "LLMResponse", "LocalLLMClient"]
