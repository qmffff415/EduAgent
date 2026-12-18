"""backend/core/logger.py 单元测试。"""

import sys
from datetime import datetime
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.logger import LOG_DIR, get_logger


def test_structured_logging_to_daily_file() -> None:
    """验证事件名 + 键值对结构化日志能写入 logs/YYYY-MM-DD.log。"""
    log = get_logger("test.logger")
    marker = f"evt_{datetime.now():%H%M%S%f}"

    log.info("user_login", marker=marker, user_id="u_001", role="student", ok=True)
    log.warning("rate_limit_near", marker=marker, remaining=3, note="high traffic")

    for handler in log._logger.parent.handlers:
        handler.flush()

    expected_file = LOG_DIR / f"{datetime.now():%Y-%m-%d}.log"
    assert expected_file.is_file()

    content = expected_file.read_text(encoding="utf-8")
    assert f"user_login | marker={marker} user_id=u_001 role=student ok=True" in content
    assert f'rate_limit_near | marker={marker} remaining=3 note="high traffic"' in content

    print(f"\n[PASS] 日志文件已生成: {expected_file}")


def test_exception_logging() -> None:
    """验证 exception() 能记录异常堆栈与结构化字段。"""
    log = get_logger("test.error")
    marker = f"err_{datetime.now():%H%M%S%f}"

    try:
        raise ValueError("模拟异常")
    except ValueError:
        log.exception("db_query_failed", marker=marker, table="users")

    for handler in log._logger.parent.handlers:
        handler.flush()

    expected_file = LOG_DIR / f"{datetime.now():%Y-%m-%d}.log"
    content = expected_file.read_text(encoding="utf-8")
    assert f"db_query_failed | marker={marker} table=users" in content
    assert "ValueError: 模拟异常" in content

    print(f"\n[PASS] 异常堆栈与结构化字段记录成功: {marker}")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
