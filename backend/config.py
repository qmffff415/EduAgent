"""全局配置模块：使用 Pydantic BaseSettings 读取并校验 .env.local 中的环境变量。"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

# 定位项目根目录及 .env.local，确保从任意工作目录启动都能正确加载配置
BASE_DIR = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = BASE_DIR / ".env.local"


class Settings(BaseSettings):
    """EduAgent 全局配置类，自动加载并校验 .env.local 配置项。"""

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ===== 数据库（PostgreSQL）=====
    DB_HOST: str = Field(default="localhost", min_length=1)
    DB_PORT: int = Field(default=5433, ge=1, le=65535)
    DB_NAME: str = Field(default="eduagent", min_length=1)
    DB_USER: str = Field(default="eduagent_user", min_length=1)
    DB_PASSWORD: str = Field(..., min_length=1)

    # ===== Milvus 向量库 =====
    MILVUS_HOST: str = Field(default="localhost", min_length=1)
    MILVUS_PORT: int = Field(default=19531, ge=1, le=65535)

    # ===== 大模型（本地 vLLM / Qwen3-4B-AWQ）=====
    LLM_BASE_URL: str = Field(default="http://127.0.0.1:8000/v1", min_length=1)
    LLM_API_KEY: str = Field(default="EMPTY", min_length=1)
    LLM_MODEL: str = Field(default="qwen3-4b-awq", min_length=1)
    LLM_MAX_MODEL_LEN: int = Field(default=4096, ge=1)
    LLM_MAX_TOKENS: int = Field(default=1024, ge=1)
    LLM_TEMPERATURE: float = Field(default=0.1, ge=0.0, le=2.0)
    LLM_ENABLE_THINKING: bool = Field(default=True)

    # ===== 本地模型路径 =====
    RERANKER_MODEL_PATH: str = Field(default="./models/reranker/bge-reranker-large", min_length=1)
    CLASSIFIER_MODEL_PATH: str = Field(default="./models/classifier/all-MiniLM-L6-v2", min_length=1)
    BGE_M3_MODEL_PATH: str = Field(default="./models/embedding/bge-m3", min_length=1)

    # ===== JWT 认证 =====
    JWT_SECRET_KEY: str = Field(..., min_length=1)
    JWT_ALGORITHM: str = Field(default="HS256", min_length=1)
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=10080, ge=1)

    # ===== Web 搜索（可选，留空则用免费的 DuckDuckGo）=====
    TAVILY_API_KEY: str = Field(default="")

    # ===== 应用配置 =====
    APP_ENV: Literal["local", "dev", "staging", "prod"] = Field(default="local")
    APP_DEBUG: bool = Field(default=True)
    APP_HOST: str = Field(default="0.0.0.0", min_length=1)
    APP_PORT: int = Field(default=8000, ge=1, le=65535)
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(default="INFO")
    DEFAULT_TENANT_ID: str = Field(default="tenant_default", min_length=1)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # 让 .env.local 优先于系统环境变量，避免被宿主机同名全局环境变量覆盖
        return init_settings, dotenv_settings, env_settings, file_secret_settings

    @field_validator("LLM_BASE_URL")
    @classmethod
    def validate_llm_base_url(cls, value: str) -> str:
        """校验并规范化大模型接口 URL。"""
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError("LLM_BASE_URL 必须以 http:// 或 https:// 开头")
        return cleaned

    @field_validator("LOG_LEVEL", mode="before")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        """将日志级别统一转为大写。"""
        return value.strip().upper() if isinstance(value, str) else value

    @property
    def async_database_url(self) -> str:
        """SQLAlchemy + asyncpg 异步数据库连接串。"""
        return (
            f"postgresql+asyncpg://{self.DB_USER}:{self.DB_PASSWORD}"
            f"@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
        )

    @property
    def sync_database_url(self) -> str:
        """同步 PostgreSQL 数据库连接串。"""
        return (
            f"postgresql://{self.DB_USER}:{self.DB_PASSWORD}"
            f"@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
        )


@lru_cache
def get_settings() -> Settings:
    """缓存全局配置实例，便于 FastAPI Depends 注入。"""
    return Settings()


settings = get_settings()
