"""
配置管理模块
- 环境变量加载
- Logging 配置
"""
import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

# 项目根目录
PROJECT_ROOT = Path(__file__).parent

# 数据文件路径 (替换数据时保持文件名 companies.xlsx 不变)
DATA_FILE = PROJECT_ROOT / "data" / "companies.xlsx"

# Prompts 目录
PROMPTS_DIR = PROJECT_ROOT / "prompts"

# DeepSeek API 配置
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# LLM 默认参数
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "4096"))
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "60"))

# 匹配默认参数
DEFAULT_TOP_N = int(os.getenv("DEFAULT_TOP_N", "10"))


def setup_logging(level: str = "INFO", log_file: str | None = None) -> logging.Logger:
    """
    配置 logging

    Args:
        level: 日志级别 (DEBUG, INFO, WARNING, ERROR)
        log_file: 可选的日志文件路径

    Returns:
        配置好的 logger
    """
    # 创建 logger
    logger = logging.getLogger("ai_vc_matching")
    logger.setLevel(getattr(logging, level.upper()))

    # 清除已有的 handlers
    logger.handlers.clear()

    # 控制台 handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, level.upper()))

    # 格式化
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(name)s.%(funcName)s:%(lineno)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件 handler (可选)
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "ai_vc_matching") -> logging.Logger:
    """获取 logger 实例"""
    return logging.getLogger(name)


# 默认初始化 logger
logger = setup_logging(level=os.getenv("LOG_LEVEL", "INFO"))
