"""backend/dependencies.py 中 get_db() 单元测试。"""

import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.dependencies import close_db_engine, get_db


@pytest.mark.asyncio
async def test_get_db_query_and_auto_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 get_db() 能正常获取会话执行查询，并在结束时自动提交与关闭。"""
    gen = get_db()
    session = await anext(gen)

    commit_spy = AsyncMock(wraps=session.commit)
    close_spy = AsyncMock(wraps=session.close)
    monkeypatch.setattr(session, "commit", commit_spy)
    monkeypatch.setattr(session, "close", close_spy)

    result = await session.execute(text("SELECT 1"))
    assert result.scalar() == 1

    with pytest.raises(StopAsyncIteration):
        await anext(gen)

    commit_spy.assert_awaited_once()
    assert close_spy.await_count >= 1
    await close_db_engine()
    print("\n[PASS] get_db() 正常查询、自动 commit 与 close 校验通过")


@pytest.mark.asyncio
async def test_get_db_auto_rollback_on_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 get_db() 在业务异常时自动回滚并关闭会话。"""
    gen = get_db()
    session = await anext(gen)

    rollback_spy = AsyncMock(wraps=session.rollback)
    close_spy = AsyncMock(wraps=session.close)
    monkeypatch.setattr(session, "rollback", rollback_spy)
    monkeypatch.setattr(session, "close", close_spy)

    with pytest.raises(RuntimeError, match="模拟业务异常"):
        await gen.athrow(RuntimeError("模拟业务异常"))

    rollback_spy.assert_awaited_once()
    assert close_spy.await_count >= 1
    await close_db_engine()
    print("\n[PASS] get_db() 异常自动 rollback 与 close 校验通过")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
