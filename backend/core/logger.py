"""全项目统一日志工具：支持事件名 + 键值对结构化日志，按日期切分存放在 logs/ 目录。"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any

from backend.config import BASE_DIR, settings

LOG_DIR = BASE_DIR / "logs"
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_STD_LOGGING_KWARGS = {"exc_info", "stack_info", "stacklevel", "extra"}


def _format_value(value: Any) -> str:
    """将结构化字段值格式化为单行紧凑字符串。"""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False) if (" " in value or "=" in value) else value
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def _format_event(event: str, fields: dict[str, Any]) -> str:
    """将事件名与键值对拼接为统一的结构化日志文本。"""
    if not fields:
        return event
    kv_str = " ".join(f"{k}={_format_value(v)}" for k, v in fields.items())
    return f"{event} | {kv_str}"


def _build_root_handlers(log_dir: Path, level: int) -> tuple[logging.Handler, logging.Handler]:
    """构建控制台与按天轮转的文件日志处理器。"""
    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    log_file = log_dir / f"{datetime.now():%Y-%m-%d}.log"
    file_handler = TimedRotatingFileHandler(
        filename=str(log_file),
        when="midnight",
        interval=1,
        backupCount=30,
        encoding="utf-8",
    )
    file_handler.suffix = "%Y-%m-%d"
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    return console_handler, file_handler


class StructuredLogger:
    """支持 `logger.info("event_name", key=value)` 写法的结构化日志器。"""

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    @property
    def name(self) -> str:
        return self._logger.name

    @property
    def level(self) -> int:
        return self._logger.level

    def _log(self, level: int, event: str, *args: Any, **kwargs: Any) -> None:
        if not self._logger.isEnabledFor(level):
            return
        std_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in _STD_LOGGING_KWARGS}
        if args and not kwargs:
            self._logger.log(level, event, *args, **std_kwargs)
            return
        message = _format_event(event, kwargs)
        self._logger.log(level, message, **std_kwargs)

    def debug(self, event: str, *args: Any, **kwargs: Any) -> None:
        self._log(logging.DEBUG, event, *args, **kwargs)

    def info(self, event: str, *args: Any, **kwargs: Any) -> None:
        self._log(logging.INFO, event, *args, **kwargs)

    def warning(self, event: str, *args: Any, **kwargs: Any) -> None:
        self._log(logging.WARNING, event, *args, **kwargs)

    def error(self, event: str, *args: Any, **kwargs: Any) -> None:
        self._log(logging.ERROR, event, *args, **kwargs)

    def exception(self, event: str, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("exc_info", True)
        self._log(logging.ERROR, event, *args, **kwargs)

    def critical(self, event: str, *args: Any, **kwargs: Any) -> None:
        self._log(logging.CRITICAL, event, *args, **kwargs)


_configured = False


def setup_logging(log_dir: Path = LOG_DIR, log_level: str | None = None) -> None:
    """初始化全局日志配置（幂等，重复调用不会叠加重复 handler）。"""
    global _configured
    if _configured:
        return

    level_name = (log_level or settings.LOG_LEVEL).upper()
    level = getattr(logging, level_name, logging.INFO)

    root_logger = logging.getLogger("eduagent")
    root_logger.setLevel(level)
    root_logger.propagate = False

    if not root_logger.handlers:
        console_handler, file_handler = _build_root_handlers(log_dir, level)
        root_logger.addHandler(console_handler)
        root_logger.addHandler(file_handler)

    _configured = True


def get_logger(name: str = "eduagent") -> StructuredLogger:
    """获取指定模块的结构化日志器。"""
    setup_logging()
    logger_name = name if name.startswith("eduagent") else f"eduagent.{name}"
    return StructuredLogger(logging.getLogger(logger_name))


logger = get_logger()
