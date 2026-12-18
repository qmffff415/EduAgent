# 客户端接入指南 (Qwen3-4B-AWQ / vLLM)

本文档说明各类客户端如何接入本地运行的 vLLM OpenAI 兼容推理服务。

---

## 1. 基础连接信息

默认配置（来自 [.env](.env) 与 [configs/server.yaml](configs/server.yaml)）：

| 配置项 | 默认值 | 说明 |
| :--- | :--- | :--- |
| **Base URL** | `http://127.0.0.1:8000/v1` | 若从 Windows 宿主机访问 WSL2 内服务，通常也可直接用 `http://localhost:8000/v1`；局域网访问请替换为宿主机 IP |
| **Model** | `qwen3-4b-awq` | 对应 `SERVED_MODEL_NAME` |
| **API Key** | `EMPTY`（任意非空字符串） | 当 `.env` 中 `VLLM_API_KEY` 为空时不校验鉴权，但 OpenAI SDK 要求必填非空字符串；若设置了 `VLLM_API_KEY`，客户端需传入对应密钥 |
| **最大上下文** | `4096` tokens | 受 `max_model_len: 4096` 限制（输入 + 输出总长度） |

常用接口路径：
- 健康检查：`GET http://127.0.0.1:8000/health`（返回 HTTP `200`）
- 模型列表：`GET http://127.0.0.1:8000/v1/models`
- 对话补全：`POST http://127.0.0.1:8000/v1/chat/completions`
- 文本补全：`POST http://127.0.0.1:8000/v1/completions`

---

## 2. Qwen3 思考模式说明（重要）

服务端已在 [configs/server.yaml](configs/server.yaml) 中启用 `reasoning_parser: "qwen3"`：
- **默认开启思考模式**：模型先生成思考过程再输出最终回答。vLLM 会自动将思考过程放入返回消息的 `reasoning` 字段，最终回答放入 `content` 字段。
  - 注意：若 `max_tokens` 设置过小（例如 `128`），可能思考尚未结束就被截断，导致 `content` 为空。思考模式下建议 `max_tokens >= 1024`。
- **关闭思考模式（快速直出）**：在请求体中附加 `chat_template_kwargs: {"enable_thinking": false}`，模型将跳过思考过程直接流式或非流式输出 `content`，延迟更低、耗费 token 更少。

---

## 3. 接入示例

### 3.1 Python（官方 `openai` SDK）

安装依赖：`pip install openai`（项目内 `.venv` 已自带）。

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="EMPTY",  # 若 .env 配置了 VLLM_API_KEY，请替换为真实密钥
)

# 1) 非流式（默认开启 Qwen3 思考模式）
resp = client.chat.completions.create(
    model="qwen3-4b-awq",
    messages=[
        {"role": "system", "content": "你是一个简洁、准确的助手。"},
        {"role": "user", "content": "用三点总结异步编程的优势。"},
    ],
    max_tokens=1024,
    temperature=0.6,
)
msg = resp.choices[0].message
print("思考过程:", getattr(msg, "reasoning", None))
print("最终回答:", msg.content)

# 2) 流式输出（关闭思考模式，适合低延迟对话）
stream = client.chat.completions.create(
    model="qwen3-4b-awq",
    messages=[{"role": "user", "content": "写一个 Python 快速排序函数。"}],
    max_tokens=512,
    temperature=0.6,
    stream=True,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
print()
```

项目自带的可运行示例见 [examples/chat_demo.py](examples/chat_demo.py)。

---

### 3.2 `curl` 命令行调用

**健康检查与模型列表：**
```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/v1/models
```

**非流式对话（关闭思考模式）：**
```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-4b-awq",
    "messages": [{"role": "user", "content": "用一句话介绍什么是vLLM。"}],
    "max_tokens": 256,
    "temperature": 0.6,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

**流式对话（SSE）：**
```bash
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-4b-awq",
    "messages": [{"role": "user", "content": "1到100的和是多少？"}],
    "max_tokens": 512,
    "stream": true,
    "chat_template_kwargs": {"enable_thinking": false}
  }'
```

*(若在 `.env` 中设置了 `VLLM_API_KEY`，请在 `curl` 中增加 `-H "Authorization: Bearer 你的密钥"`。)*

---

### 3.3 Node.js / TypeScript（`openai` SDK）

```ts
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://127.0.0.1:8000/v1",
  apiKey: "EMPTY",
});

const completion = await client.chat.completions.create({
  model: "qwen3-4b-awq",
  messages: [{ role: "user", content: "你好，请自我介绍一下。" }],
  max_tokens: 512,
  temperature: 0.6,
  // @ts-expect-error vLLM extension field
  chat_template_kwargs: { enable_thinking: false },
});

console.log(completion.choices[0].message.content);
```

---

### 3.4 桌面客户端 / IDE 插件接入

所有支持 **OpenAI Compatible（OpenAI 兼容接口）** 的工具（如 Cherry Studio、Chatbox、Open WebUI、Continue、Cline 等）均按以下参数填写：

- **Provider / 接口类型**：`OpenAI` / `OpenAI Compatible`
- **API Base URL**：`http://127.0.0.1:8000/v1`（部分工具只需填到 `http://127.0.0.1:8000`，以工具界面提示为准）
- **API Key**：`EMPTY`（或你在 `.env` 中设置的 `VLLM_API_KEY`）
- **Model ID**：`qwen3-4b-awq`

---

## 4. 常见问题排查

1. **连接被拒绝 (`Connection refused`)**
   - 确认服务端已启动：`bash scripts/start.sh --daemon`，查看日志 `tail -f logs/vllm.log` 确认出现 `Application startup complete.`。
2. **返回 `content` 为 `null` 或空字符串**
   - 思考模式下 `max_tokens` 不足导致推理未完成就截断。调大 `max_tokens`（如 `1024`），或传入 `"chat_template_kwargs": {"enable_thinking": false}` 关闭思考模式。
3. **报错 `400 Bad Request` 提示上下文超长**
   - 当前 `max_model_len` 为 `4096`，请缩减输入历史消息或调小 `max_tokens`；如需更长上下文，可适当调高 [configs/server.yaml](configs/server.yaml) 中的 `max_model_len`（注意 8 GB 显存余量）。
4. **报 `401 Unauthorized`**
   - 检查 [.env](.env) 是否配置了 `VLLM_API_KEY`，客户端请求头需携带匹配的 `Bearer` Token。
