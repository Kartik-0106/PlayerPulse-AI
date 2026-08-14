"""
Centralized structured logging using loguru.
Import `logger` anywhere in the codebase for consistent, leveled, rotating logs.
"""
import sys
from loguru import logger as _logger
from src.config import get_settings

settings = get_settings()

_logger.remove()
_logger.add(
    sys.stdout,
    level=settings.log_level,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
           "<cyan>{module}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    colorize=True,
)
_logger.add(
    settings.root_dir / "logs" / "playerpulse_{time:YYYY-MM-DD}.log",
    level="DEBUG",
    rotation="00:00",
    retention="14 days",
    compression="zip",
    enqueue=True,
    backtrace=True,
    diagnose=False,
)

logger = _logger
