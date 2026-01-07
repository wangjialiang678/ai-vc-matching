"""
理由生成模块
- 使用 LLM 为匹配结果生成匹配理由和风险提示
"""
import json
from typing import Any

import pandas as pd

from config import PROMPTS_DIR, get_logger
from src.llm_client import LLMClient, create_llm_client

logger = get_logger(__name__)


def load_prompt_template() -> str:
    """加载理由生成的 prompt 模板"""
    prompt_file = PROMPTS_DIR / "explain.txt"
    if not prompt_file.exists():
        raise FileNotFoundError(f"Prompt 文件不存在: {prompt_file}")

    return prompt_file.read_text(encoding="utf-8")


def explain_matches(
    candidates: pd.DataFrame,
    constraints: dict[str, Any],
    llm_client: LLMClient | None = None,
    api_key: str | None = None,
) -> list[dict]:
    """
    为候选企业生成匹配理由

    Args:
        candidates: 候选企业 DataFrame
        constraints: 约束条件字典
        llm_client: LLM 客户端实例 (可选)
        api_key: API Key (如果未提供 llm_client)

    Returns:
        匹配理由列表，每个元素包含 company_name, match_reasons, risk_notes
    """
    if len(candidates) == 0:
        logger.warning("没有候选企业，跳过理由生成")
        return []

    logger.info(f"开始为 {len(candidates)} 家企业生成匹配理由")

    # 创建或使用现有客户端
    if llm_client is None:
        llm_client = create_llm_client("deepseek", api_key=api_key)

    # 准备候选企业数据
    candidates_data = _prepare_candidates_data(candidates)

    # 准备需求摘要
    demand_summary = _format_demand_summary(constraints)

    # 加载 prompt 模板
    prompt_template = load_prompt_template()
    prompt = prompt_template.replace(
        "{demand_summary}", demand_summary
    ).replace(
        "{candidates_json}", json.dumps(candidates_data, ensure_ascii=False, indent=2)
    )

    # 调用 LLM
    logger.debug("调用 LLM 生成理由...")
    try:
        explanations = llm_client.chat_json(prompt)
    except ValueError as e:
        logger.error(f"LLM 返回的 JSON 解析失败: {e}")
        # 返回默认结构
        return _generate_fallback_explanations(candidates)

    # 验证和规范化
    explanations = _validate_explanations(explanations, candidates)

    logger.info(f"理由生成完成: {len(explanations)} 条")

    return explanations


def _prepare_candidates_data(df: pd.DataFrame) -> list[dict]:
    """准备候选企业数据，转换为 LLM 可读的格式"""
    data = []

    # 选择要展示的字段
    display_columns = [
        "company_name", "industry_1", "industry_2", "province", "city",
        "net_profit", "revenue", "round", "headcount", "score"
    ]

    for _, row in df.iterrows():
        item = {}
        for col in display_columns:
            if col in row.index:
                value = row[col]
                # 处理特殊值
                if pd.isna(value):
                    continue
                if col in ["net_profit", "revenue"] and value < 0:
                    continue  # 跳过无效财务数据
                if col == "score":
                    item[col] = round(float(value), 1)
                else:
                    item[col] = value

        data.append(item)

    return data


def _format_demand_summary(constraints: dict) -> str:
    """格式化需求摘要"""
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
        parts.append(f"目标地区: {', '.join(region['provinces'])}")

    # 财务
    financials = constraints.get("financials", {})
    if financials.get("net_profit_min"):
        parts.append(f"净利润要求: >= {financials['net_profit_min']}万元")
    if financials.get("revenue_min"):
        parts.append(f"营收要求: >= {financials['revenue_min']}万元")

    # 轮次
    round_info = constraints.get("round", {})
    if round_info.get("include"):
        parts.append(f"目标轮次: {', '.join(round_info['include'])}")

    # 其他要求
    if constraints.get("other_requirements"):
        parts.append(f"其他要求: {', '.join(constraints['other_requirements'])}")

    # 摘要
    if constraints.get("summary"):
        parts.insert(0, f"需求概述: {constraints['summary']}")

    return "\n".join(parts) if parts else "未指定具体要求"


def _validate_explanations(explanations: Any, candidates: pd.DataFrame) -> list[dict]:
    """验证和规范化理由数据"""
    if not isinstance(explanations, list):
        logger.warning("理由数据不是列表，尝试转换")
        explanations = [explanations] if isinstance(explanations, dict) else []

    validated = []
    company_names = set(candidates["company_name"].values)

    for exp in explanations:
        if not isinstance(exp, dict):
            continue

        company_name = exp.get("company_name", "")
        if company_name not in company_names:
            logger.warning(f"公司名不匹配: {company_name}")
            continue

        validated.append({
            "company_name": company_name,
            "match_reasons": _ensure_string_list(exp.get("match_reasons", [])),
            "risk_notes": _ensure_string_list(exp.get("risk_notes", [])),
        })

    return validated


def _ensure_string_list(value) -> list[str]:
    """确保值是字符串列表"""
    if not isinstance(value, list):
        return [str(value)] if value else []
    return [str(v) for v in value]


def _generate_fallback_explanations(candidates: pd.DataFrame) -> list[dict]:
    """生成后备理由（当 LLM 调用失败时）"""
    explanations = []

    for _, row in candidates.iterrows():
        reasons = []
        risks = []

        # 基于数据生成简单理由
        if "industry_1" in row.index:
            reasons.append(f"所属行业: {row['industry_1']}")

        if "net_profit" in row.index and row["net_profit"] >= 0:
            reasons.append(f"净利润: {row['net_profit']}万元")

        if "round" in row.index:
            reasons.append(f"融资轮次: {row['round']}")

        if "headcount" in row.index and row["headcount"] < 50:
            risks.append("人员规模较小")

        explanations.append({
            "company_name": row.get("company_name", "未知"),
            "match_reasons": reasons or ["符合基本筛选条件"],
            "risk_notes": risks,
        })

    return explanations


def merge_explanations_with_candidates(
    candidates: pd.DataFrame,
    explanations: list[dict],
) -> list[dict]:
    """
    将理由与候选企业数据合并

    Args:
        candidates: 候选企业 DataFrame
        explanations: 理由列表

    Returns:
        合并后的结果列表
    """
    # 创建理由查找字典
    exp_dict = {e["company_name"]: e for e in explanations}

    results = []
    for _, row in candidates.iterrows():
        company_name = row.get("company_name", "")

        result = {
            "company_name": company_name,
            "industry_1": row.get("industry_1", ""),
            "industry_2": row.get("industry_2", ""),
            "province": row.get("province", ""),
            "city": row.get("city", ""),
            "net_profit": row.get("net_profit") if row.get("net_profit", -1) >= 0 else None,
            "revenue": row.get("revenue") if row.get("revenue", -1) >= 0 else None,
            "round": row.get("round", ""),
            "headcount": row.get("headcount"),
            "score": row.get("score"),
            "match_reasons": [],
            "risk_notes": [],
        }

        # 合并理由
        if company_name in exp_dict:
            exp = exp_dict[company_name]
            result["match_reasons"] = exp.get("match_reasons", [])
            result["risk_notes"] = exp.get("risk_notes", [])

        results.append(result)

    return results


if __name__ == "__main__":
    # 测试
    from src.data_loader import load_data
    from src.matcher import match

    df = load_data()

    constraints = {
        "industry": {"keywords": ["仪器"]},
        "financials": {"net_profit_min": 1000},
        "summary": "寻找仪器仪表行业，净利润1000万以上的企业",
    }

    _, top = match(df, constraints, top_n=3)

    print(f"Top 3 候选企业:")
    print(top[["company_name", "industry_1", "net_profit", "score"]])

    print("\n生成匹配理由...")
    explanations = explain_matches(top, constraints)
    print(json.dumps(explanations, ensure_ascii=False, indent=2))
