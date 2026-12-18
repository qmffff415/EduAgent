"""本地 WSL vLLM (OpenAI 兼容接口) 客户端封装。

支持同步 / 异步调用、流式 / 非流式输出、Qwen3 思考模式开关以及健康检查。
配置直接复用 `backend.config.settings`。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, AsyncIterator, Iterator

import httpx
from openai import AsyncOpenAI, OpenAI

from backend.config import Settings, settings


@dataclass(slots=True)
class LLMConfig:
    """本地 vLLM 连接与推理默认配置。"""

    base_url: str = settings.LLM_BASE_URL
    api_key: str = settings.LLM_API_KEY
    model: str = settings.LLM_MODEL
    max_model_len: int = settings.LLM_MAX_MODEL_LEN
    max_tokens: int = settings.LLM_MAX_TOKENS
    temperature: float = settings.LLM_TEMPERATURE
    enable_thinking: bool = settings.LLM_ENABLE_THINKING
    timeout: float = 60.0

    @classmethod
    def from_settings(cls, cfg: Settings = settings) -> LLMConfig:
        """从全局 Settings 实例构造 LLMConfig。"""
        return cls(
            base_url=cfg.LLM_BASE_URL,
            api_key=cfg.LLM_API_KEY,
            model=cfg.LLM_MODEL,
            max_model_len=cfg.LLM_MAX_MODEL_LEN,
            max_tokens=cfg.LLM_MAX_TOKENS,
            temperature=cfg.LLM_TEMPERATURE,
            enable_thinking=cfg.LLM_ENABLE_THINKING,
        )

    @property
    def server_root_url(self) -> str:
        """返回不带 `/v1` 后缀的服务根地址，用于 `/health` 检查。"""
        base = self.base_url.rstrip("/")
        return base[:-3] if base.endswith("/v1") else base


@dataclass(slots=True)
class LLMResponse:
    """非流式对话响应。"""

    content: str
    reasoning: str | None = None
    model: str = ""
    finish_reason: str | None = None
    usage: dict[str, int] | None = None


def _parse_response(resp: Any) -> LLMResponse:
    """将 OpenAI ChatCompletion 响应统一转换为 LLMResponse。"""
    choice = resp.choices[0]
    msg = choice.message
    return LLMResponse(
        content=msg.content or "",
        reasoning=getattr(msg, "reasoning", None),
        model=resp.model,
        finish_reason=choice.finish_reason,
        usage=resp.usage.model_dump() if resp.usage else None,
    )


def _parse_stream_chunk(chunk: Any) -> dict[str, str | None] | None:
    """提取流式 chunk 中的 content 与 reasoning 增量。"""
    if not chunk.choices:
        return None
    delta = chunk.choices[0].delta
    content = delta.content
    reasoning = getattr(delta, "reasoning", None)
    if not (content or reasoning):
        return None
    return {"content": content, "reasoning": reasoning}


class LocalLLMClient:
    """本地 vLLM OpenAI 兼容客户端（同时支持同步与异步）。"""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig.from_settings()
        self._sync_client: OpenAI | None = None
        self._async_client: AsyncOpenAI | None = None

    @property
    def sync_client(self) -> OpenAI:
        if self._sync_client is None:
            self._sync_client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.timeout,
            )
        return self._sync_client

    @property
    def async_client(self) -> AsyncOpenAI:
        if self._async_client is None:
            self._async_client = AsyncOpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.timeout,
            )
        return self._async_client

    def _build_kwargs(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
        stream: bool = False,
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        thinking = self.config.enable_thinking if enable_thinking is None else enable_thinking
        merged_extra_body: dict[str, Any] = dict(extra_body) if extra_body else {}
        chat_kwargs = dict(merged_extra_body.get("chat_template_kwargs") or {})
        chat_kwargs.setdefault("enable_thinking", thinking)
        merged_extra_body["chat_template_kwargs"] = chat_kwargs

        return {
            "model": model or self.config.model,
            "messages": messages,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
            "temperature": self.config.temperature if temperature is None else temperature,
            "stream": stream,
            "extra_body": merged_extra_body,
            **kwargs,
        }

    def health_check(self, timeout: float = 5.0) -> bool:
        """检查 vLLM 服务 `/health` 端点是否返回 200。"""
        try:
            return httpx.get(f"{self.config.server_root_url}/health", timeout=timeout).status_code == 200
        except httpx.HTTPError:
            return False

    async def ahealth_check(self, timeout: float = 5.0) -> bool:
        """异步检查 vLLM 服务 `/health` 端点是否返回 200。"""
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.get(f"{self.config.server_root_url}/health")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def list_models(self) -> list[str]:
        """获取服务端当前加载的模型 ID 列表。"""
        return [m.id for m in self.sync_client.models.list().data]

    async def alist_models(self) -> list[str]:
        """异步获取服务端当前加载的模型 ID 列表。"""
        return [m.id for m in (await self.async_client.models.list()).data]

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """同步非流式对话补全。"""
        req = self._build_kwargs(
            messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            stream=False,
            extra_body=extra_body,
            **kwargs,
        )
        return _parse_response(self.sync_client.chat.completions.create(**req))

    async def achat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """异步非流式对话补全。"""
        req = self._build_kwargs(
            messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            stream=False,
            extra_body=extra_body,
            **kwargs,
        )
        return _parse_response(await self.async_client.chat.completions.create(**req))

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Iterator[dict[str, str | None]]:
        """同步流式对话补全，逐块产出 `{'content': ..., 'reasoning': ...}`。"""
        req = self._build_kwargs(
            messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            stream=True,
            extra_body=extra_body,
            **kwargs,
        )
        for chunk in self.sync_client.chat.completions.create(**req):
            if parsed := _parse_stream_chunk(chunk):
                yield parsed

    async def astream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[dict[str, str | None]]:
        """异步流式对话补全，逐块产出 `{'content': ..., 'reasoning': ...}`。"""
        req = self._build_kwargs(
            messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            stream=True,
            extra_body=extra_body,
            **kwargs,
        )
        stream = await self.async_client.chat.completions.create(**req)
        async for chunk in stream:
            if parsed := _parse_stream_chunk(chunk):
                yield parsed

    def ask(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        enable_thinking: bool | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        """单轮问答快捷方法。"""
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.chat(
            messages,
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def close(self) -> None:
        """关闭底层 HTTP 客户端连接。"""
        if self._sync_client is not None:
            self._sync_client.close()
            self._sync_client = None

    async def aclose(self) -> None:
        """异步关闭底层 HTTP 客户端连接。"""
        if self._async_client is not None:
            await self._async_client.close()
            self._async_client = None


if __name__ == "__main__":
    client = LocalLLMClient()
    print(f"Base URL : {client.config.base_url}")
    print(f"Model    : {client.config.model}")
    if not client.health_check():
        print("vLLM 服务未就绪，请先在 WSL 中启动 vLLM 服务。")
    else:
        print("Models   :", client.list_models())
        res = client.ask("用一句话介绍什么是 vLLM。", enable_thinking=False, max_tokens=256)
        print("Response :", res.content)
    client.close()
