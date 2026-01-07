"""
LLM 客户端模块
- 基类定义
- DeepSeek 实现
- 可扩展支持其他模型
"""
import re
import json
from abc import ABC, abstractmethod
from typing import Any

import httpx

from config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LLM_TIMEOUT,
    get_logger,
)

logger = get_logger(__name__)


class LLMClient(ABC):
    """LLM 客户端基类"""

    @abstractmethod
    def chat(self, prompt: str, system: str = "") -> str:
        """
        发送聊天请求

        Args:
            prompt: 用户提示
            system: 系统提示

        Returns:
            模型响应文本
        """
        pass

    def chat_json(self, prompt: str, system: str = "") -> dict[str, Any]:
        """
        发送聊天请求并解析 JSON 响应

        Args:
            prompt: 用户提示
            system: 系统提示

        Returns:
            解析后的 JSON 对象
        """
        response = self.chat(prompt, system)
        return self._extract_json(response)

    def _extract_json(self, text: str) -> dict[str, Any]:
        """
        从文本中提取 JSON

        支持处理:
        - 纯 JSON
        - markdown 代码块包裹的 JSON
        """
        # 尝试直接解析
        text = text.strip()

        # 移除 markdown 代码块
        if text.startswith("```"):
            # 匹配 ```json 或 ``` 开头
            match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
            if match:
                text = match.group(1).strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            logger.error(f"JSON 解析失败: {e}")
            logger.debug(f"原始文本: {text[:500]}...")
            raise ValueError(f"无法解析 JSON 响应: {e}")


class DeepSeekClient(LLMClient):
    """DeepSeek API 客户端"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: int | None = None,
    ):
        """
        初始化 DeepSeek 客户端

        Args:
            api_key: API 密钥 (默认从环境变量读取)
            base_url: API 基础 URL
            model: 模型名称
            temperature: 温度参数
            max_tokens: 最大 token 数
            timeout: 请求超时时间 (秒)
        """
        self.api_key = api_key or DEEPSEEK_API_KEY
        self.base_url = base_url or DEEPSEEK_BASE_URL
        self.model = model or DEEPSEEK_MODEL
        self.temperature = temperature if temperature is not None else LLM_TEMPERATURE
        self.max_tokens = max_tokens or LLM_MAX_TOKENS
        self.timeout = timeout or LLM_TIMEOUT

        if not self.api_key:
            raise ValueError("DEEPSEEK_API_KEY 未设置")

        logger.info(f"DeepSeek 客户端初始化: model={self.model}, base_url={self.base_url}")

    def chat(self, prompt: str, system: str = "") -> str:
        """
        调用 DeepSeek Chat API

        Args:
            prompt: 用户提示
            system: 系统提示

        Returns:
            模型响应文本
        """
        logger.debug(f"发送请求: prompt={prompt[:100]}...")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                response.raise_for_status()
                result = response.json()

            content = result["choices"][0]["message"]["content"]
            logger.debug(f"收到响应: {content[:100]}...")

            # 记录 token 使用情况
            usage = result.get("usage", {})
            logger.info(
                f"Token 使用: prompt={usage.get('prompt_tokens', '?')}, "
                f"completion={usage.get('completion_tokens', '?')}, "
                f"total={usage.get('total_tokens', '?')}"
            )

            return content

        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP 错误: {e.response.status_code} - {e.response.text}")
            raise
        except httpx.TimeoutException:
            logger.error(f"请求超时 (>{self.timeout}s)")
            raise
        except Exception as e:
            logger.error(f"请求失败: {e}")
            raise


# 工厂函数
def create_llm_client(provider: str = "deepseek", **kwargs) -> LLMClient:
    """
    创建 LLM 客户端

    Args:
        provider: 提供商名称 (目前仅支持 deepseek)
        **kwargs: 传递给客户端的参数

    Returns:
        LLM 客户端实例
    """
    if provider == "deepseek":
        return DeepSeekClient(**kwargs)
    else:
        raise ValueError(f"不支持的 LLM 提供商: {provider}")
