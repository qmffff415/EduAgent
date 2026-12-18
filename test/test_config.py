"""backend/config.py 单元测试。"""

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

# 兼容直接运行 `python test/test_config.py` 时的模块导入路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import ENV_FILE_PATH, Settings, get_settings, settings


def test_env_local_loaded() -> None:
    """验证能正确读取项目根目录下的 .env.local 配置。"""
    assert ENV_FILE_PATH.is_file()
    assert settings.DB_HOST == "localhost"
    assert settings.DB_PORT == 5433
    assert settings.DB_NAME == "eduagent"
    assert settings.MILVUS_PORT == 19531
    assert settings.LLM_BASE_URL == "http://127.0.0.1:8000/v1"
    assert settings.LLM_MODEL == "qwen3-4b-awq"
    assert settings.APP_ENV == "local"
    print(
        f"\n[PASS] .env.local 加载成功: DB={settings.DB_HOST}:{settings.DB_PORT}/{settings.DB_NAME}, "
        f"LLM={settings.LLM_BASE_URL} ({settings.LLM_MODEL}), APP_ENV={settings.APP_ENV}"
    )


def test_dotenv_overrides_os_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 .env.local 优先级高于系统残留环境变量。"""
    monkeypatch.setenv("LLM_BASE_URL", "https://stale-system-env.example.com/v1")
    fresh = Settings()
    assert fresh.LLM_BASE_URL == "http://127.0.0.1:8000/v1"
    print(f"\n[PASS] .env.local 覆盖系统环境变量: LLM_BASE_URL={fresh.LLM_BASE_URL}")


def test_database_urls() -> None:
    """验证异步与同步数据库连接串拼接正确。"""
    assert settings.async_database_url == (
        f"postgresql+asyncpg://{settings.DB_USER}:{settings.DB_PASSWORD}"
        f"@{settings.DB_HOST}:{settings.DB_PORT}/{settings.DB_NAME}"
    )
    assert settings.sync_database_url == (
        f"postgresql://{settings.DB_USER}:{settings.DB_PASSWORD}"
        f"@{settings.DB_HOST}:{settings.DB_PORT}/{settings.DB_NAME}"
    )
    print(f"\n[PASS] 数据库连接串: async={settings.async_database_url}")


def test_llm_base_url_validation() -> None:
    """验证 LLM_BASE_URL 校验与末尾斜杠清理。"""
    valid = Settings(LLM_BASE_URL="http://127.0.0.1:8000/v1/")
    assert valid.LLM_BASE_URL == "http://127.0.0.1:8000/v1"

    with pytest.raises(ValidationError):
        Settings(LLM_BASE_URL="ftp://127.0.0.1:8000/v1")
    print(f"\n[PASS] LLM_BASE_URL 校验与规范化: {valid.LLM_BASE_URL}")


def test_log_level_normalized() -> None:
    """验证小写 LOG_LEVEL 会被自动转为大写。"""
    s = Settings(LOG_LEVEL="debug")
    assert s.LOG_LEVEL == "DEBUG"
    print(f"\n[PASS] LOG_LEVEL 规范化: debug -> {s.LOG_LEVEL}")


def test_required_fields_cannot_be_empty() -> None:
    """验证必填字段为空字符串时触发校验异常。"""
    with pytest.raises(ValidationError):
        Settings(DB_PASSWORD="")

    with pytest.raises(ValidationError):
        Settings(JWT_SECRET_KEY="")
    print("\n[PASS] 必填字段非空校验生效: DB_PASSWORD / JWT_SECRET_KEY")


def test_get_settings_cached() -> None:
    """验证 get_settings 返回缓存的单例实例。"""
    assert get_settings() is get_settings()
    print("\n[PASS] get_settings() 单例缓存校验通过")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
