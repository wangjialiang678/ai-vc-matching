"""
需求解析模块
- 使用 LLM 将非结构化需求文本转换为结构化 JSON
"""
from pathlib import Path
from typing import Any

from config import PROMPTS_DIR, get_logger
from src.llm_client import LLMClient, create_llm_client

logger = get_logger(__name__)

# 默认约束结构
DEFAULT_CONSTRAINTS = {
    "industry": {
        "keywords": [],
        "primary": [],
        "exclude_keywords": [],
    },
    "region": {
        "provinces": [],
        "cities": [],
        "exclude_provinces": [],
    },
    "financials": {
        "net_profit_min": None,
        "net_profit_max": None,
        "revenue_min": None,
        "revenue_max": None,
    },
    "round": {
        "include": [],
        "exclude": [],
    },
    "headcount": {
        "min": None,
        "max": None,
    },
    "other_requirements": [],
    "summary": "",
}


def load_prompt_template() -> str:
    """加载需求解析的 prompt 模板"""
    prompt_file = PROMPTS_DIR / "demand_parse.txt"
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt 文件不存在: {prompt_file}")

    return prompt_file.read_text(encoding="utf-8")


def parse_demand(
    demand_text: str,
    llm_client: LLMClient | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """
    解析并购需求文本

    Args:
        demand_text: 原始需求文本
        llm_client: LLM 客户端实例 (可选)
        api_key: API Key (如果未提供 llm_client)

    Returns:
        结构化的约束条件字典
    """
    logger.info(f"开始解析需求: {demand_text[:100]}...")

    # 创建或使用现有客户端
    if llm_client is None:
        llm_client = create_llm_client("deepseek", api_key=api_key)

    # 加载 prompt 模板
    prompt_template = load_prompt_template()
    prompt = prompt_template.replace("{demand_text}", demand_text)

    # 调用 LLM
    logger.debug("调用 LLM 解析需求...")
    try:
        constraints = llm_client.chat_json(prompt)
    except ValueError as e:
        logger.error(f"LLM 返回的 JSON 解析失败: {e}")
        # 返回默认结构
        return _merge_with_defaults({})

    # 验证和规范化
    constraints = _validate_constraints(constraints)
    constraints = _merge_with_defaults(constraints)

    logger.info(f"解析完成: {constraints.get('summary', '')}")
    logger.debug(f"解析结果: {constraints}")

    return constraints


def _validate_constraints(constraints: dict) -> dict:
    """
    验证和规范化约束条件

    - 确保类型正确
    - 处理边界情况
    """
    validated = {}

    # 行业
    industry = constraints.get("industry", {})
    validated["industry"] = {
        "keywords": _ensure_list(industry.get("keywords")),
        "primary": _ensure_list(industry.get("primary")),
        "exclude_keywords": _ensure_list(industry.get("exclude_keywords")),
    }

    # 地区
    region = constraints.get("region", {})
    validated["region"] = {
        "provinces": _ensure_list(region.get("provinces")),
        "cities": _ensure_list(region.get("cities")),
        "exclude_provinces": _ensure_list(region.get("exclude_provinces")),
    }

    # 财务
    financials = constraints.get("financials", {})
    validated["financials"] = {
        "net_profit_min": _ensure_number(financials.get("net_profit_min")),
        "net_profit_max": _ensure_number(financials.get("net_profit_max")),
        "revenue_min": _ensure_number(financials.get("revenue_min")),
        "revenue_max": _ensure_number(financials.get("revenue_max")),
    }

    # 轮次
    round_info = constraints.get("round", {})
    validated["round"] = {
        "include": _ensure_list(round_info.get("include")),
        "exclude": _ensure_list(round_info.get("exclude")),
    }

    # 人员规模
    headcount = constraints.get("headcount", {})
    validated["headcount"] = {
        "min": _ensure_number(headcount.get("min")),
        "max": _ensure_number(headcount.get("max")),
    }

    # 其他
    validated["other_requirements"] = _ensure_list(constraints.get("other_requirements"))
    validated["summary"] = str(constraints.get("summary", ""))

    return validated


def _merge_with_defaults(constraints: dict) -> dict:
    """将解析结果与默认值合并"""
    result = DEFAULT_CONSTRAINTS.copy()

    for key, value in constraints.items():
        if key in result:
            if isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = {**result[key], **value}
            else:
                result[key] = value

    return result


def _ensure_list(value) -> list:
    """确保值是列表"""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _ensure_number(value) -> float | None:
    """确保值是数字或 None"""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def format_constraints_summary(constraints: dict) -> str:
    """
    格式化约束条件为人类可读的摘要

    Args:
        constraints: 约束条件字典

    Returns:
        格式化的摘要字符串
    """
    parts = []

    # 行业
    industry = constraints.get("industry", {})
    if industry.get("keywords"):
        parts.append(f"行业关键词: {', '.join(industry['keywords'])}")
    if industry.get("primary"):
        parts.append(f"一级行业: {', '.join(industry['primary'])}")

    # 地区
    region = constraints.get("region", {})
    if region.get("provinces"):
        parts.append(f"地区: {', '.join(region['provinces'])}")

    # 财务
    financials = constraints.get("financials", {})
    if financials.get("net_profit_min"):
        parts.append(f"净利润 >= {financials['net_profit_min']}万")
    if financials.get("revenue_min"):
        parts.append(f"营收 >= {financials['revenue_min']}万")

    # 轮次
    round_info = constraints.get("round", {})
    if round_info.get("include"):
        parts.append(f"轮次: {', '.join(round_info['include'])}")

    return " | ".join(parts) if parts else "无特定条件"


if __name__ == "__main__":
    # 测试
    test_demand = """
    某上市公司拟在AI、大数据、物联网等领域进行投资或并购有一定规模的企业，需求如下：
    1、目标企业在北京；
    2、具有较强的研发能力和自主创新能力；
    3、销售规模过亿或处于初创高成长的企业可放宽；
    4、非单纯软件企业。
    """

    constraints = parse_demand(test_demand)
    print("解析结果:")
    import json
    print(json.dumps(constraints, ensure_ascii=False, indent=2))
