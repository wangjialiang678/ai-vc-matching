"""
匹配模块
- 硬筛选 (filter)
- 简单打分 (score)
- 获取 Top N
"""
from typing import Any

import pandas as pd

from config import get_logger

logger = get_logger(__name__)


def filter_candidates(df: pd.DataFrame, constraints: dict[str, Any]) -> pd.DataFrame:
    """
    根据约束条件硬筛选候选企业

    Args:
        df: 企业数据 DataFrame
        constraints: 约束条件字典

    Returns:
        筛选后的 DataFrame
    """
    logger.info(f"开始筛选，原始数据: {len(df)} 条")

    # 初始化全部为 True 的 mask
    mask = pd.Series([True] * len(df), index=df.index)

    # 1. 行业筛选
    mask = _apply_industry_filter(df, mask, constraints.get("industry", {}))

    # 2. 地区筛选
    mask = _apply_region_filter(df, mask, constraints.get("region", {}))

    # 3. 财务筛选
    mask = _apply_financial_filter(df, mask, constraints.get("financials", {}))

    # 4. 轮次筛选
    mask = _apply_round_filter(df, mask, constraints.get("round", {}))

    # 5. 人员规模筛选
    mask = _apply_headcount_filter(df, mask, constraints.get("headcount", {}))

    result = df[mask].copy()
    logger.info(f"筛选完成: {len(result)} 条 (筛掉 {len(df) - len(result)} 条)")

    return result


def _apply_industry_filter(
    df: pd.DataFrame, mask: pd.Series, industry: dict
) -> pd.Series:
    """应用行业筛选"""
    keywords = industry.get("keywords", [])
    primary = industry.get("primary", [])
    exclude_keywords = industry.get("exclude_keywords", [])

    if not keywords and not primary:
        return mask

    # 行业匹配: keywords 和 primary 是「或」的关系
    industry_mask = pd.Series([False] * len(df), index=df.index)

    # 关键词模糊匹配
    if keywords:
        for kw in keywords:
            if "industry_1" in df.columns:
                industry_mask |= df["industry_1"].str.contains(kw, na=False, case=False)
            if "industry_2" in df.columns:
                industry_mask |= df["industry_2"].str.contains(kw, na=False, case=False)
            if "company_name" in df.columns:
                industry_mask |= df["company_name"].str.contains(kw, na=False, case=False)
        logger.debug(f"关键词匹配: {industry_mask.sum()} 条")

    # 一级行业精确匹配 (也是「或」的关系)
    if primary and "industry_1" in df.columns:
        industry_mask |= df["industry_1"].isin(primary)
        logger.debug(f"一级行业匹配后: {industry_mask.sum()} 条")

    mask &= industry_mask
    logger.debug(f"行业筛选后: {mask.sum()} 条")

    # 排除关键词
    if exclude_keywords:
        for kw in exclude_keywords:
            if "industry_1" in df.columns:
                mask &= ~df["industry_1"].str.contains(kw, na=False, case=False)
            if "industry_2" in df.columns:
                mask &= ~df["industry_2"].str.contains(kw, na=False, case=False)
        logger.debug(f"排除关键词后: {mask.sum()} 条")

    return mask


def _apply_region_filter(
    df: pd.DataFrame, mask: pd.Series, region: dict
) -> pd.Series:
    """应用地区筛选"""
    provinces = region.get("provinces", [])
    cities = region.get("cities", [])
    exclude_provinces = region.get("exclude_provinces", [])

    # MVP 阶段：地区筛选使用模糊匹配，更宽松
    # 因为数据格式可能是"省份-城市"或直接是"城市名"
    if (provinces or cities) and "region" in df.columns:
        region_mask = pd.Series([False] * len(df), index=df.index)

        # 模糊匹配省份
        for p in provinces:
            # 去掉"省"、"市"等后缀进行模糊匹配
            p_short = p.replace("省", "").replace("市", "").replace("自治区", "").replace("回族", "").replace("维吾尔", "")
            region_mask |= df["region"].str.contains(p_short, na=False, case=False)

        # 模糊匹配城市
        for c in cities:
            c_short = c.replace("市", "").replace("区", "")
            region_mask |= df["region"].str.contains(c_short, na=False, case=False)

        if region_mask.any():
            mask &= region_mask
            logger.debug(f"地区筛选后: {mask.sum()} 条")
        else:
            # 如果地区筛选没有匹配到任何结果，则跳过地区筛选
            logger.warning(f"地区筛选无匹配，跳过地区条件")

    # 排除省份
    if exclude_provinces and "region" in df.columns:
        for p in exclude_provinces:
            p_short = p.replace("省", "").replace("市", "")
            mask &= ~df["region"].str.contains(p_short, na=False, case=False)
        logger.debug(f"排除省份后: {mask.sum()} 条")

    return mask


def _apply_financial_filter(
    df: pd.DataFrame, mask: pd.Series, financials: dict
) -> pd.Series:
    """应用财务筛选"""
    # 净利润
    net_profit_min = financials.get("net_profit_min")
    net_profit_max = financials.get("net_profit_max")

    if net_profit_min is not None and "net_profit" in df.columns:
        # 只筛选有效数据 (>= 0)
        valid_mask = df["net_profit"] >= 0
        profit_mask = df["net_profit"] >= net_profit_min
        mask &= (valid_mask & profit_mask) | ~valid_mask  # 无效数据不参与筛选
        logger.debug(f"净利润下限筛选后: {mask.sum()} 条")

    if net_profit_max is not None and "net_profit" in df.columns:
        valid_mask = df["net_profit"] >= 0
        profit_mask = df["net_profit"] <= net_profit_max
        mask &= (valid_mask & profit_mask) | ~valid_mask
        logger.debug(f"净利润上限筛选后: {mask.sum()} 条")

    # 营收
    revenue_min = financials.get("revenue_min")
    revenue_max = financials.get("revenue_max")

    if revenue_min is not None and "revenue" in df.columns:
        valid_mask = df["revenue"] >= 0
        revenue_mask = df["revenue"] >= revenue_min
        mask &= (valid_mask & revenue_mask) | ~valid_mask
        logger.debug(f"营收下限筛选后: {mask.sum()} 条")

    if revenue_max is not None and "revenue" in df.columns:
        valid_mask = df["revenue"] >= 0
        revenue_mask = df["revenue"] <= revenue_max
        mask &= (valid_mask & revenue_mask) | ~valid_mask
        logger.debug(f"营收上限筛选后: {mask.sum()} 条")

    return mask


def _apply_round_filter(
    df: pd.DataFrame, mask: pd.Series, round_info: dict
) -> pd.Series:
    """应用轮次筛选"""
    include = round_info.get("include", [])
    exclude = round_info.get("exclude", [])

    if include and "round" in df.columns:
        mask &= df["round"].isin(include)
        logger.debug(f"轮次包含筛选后: {mask.sum()} 条")

    if exclude and "round" in df.columns:
        mask &= ~df["round"].isin(exclude)
        logger.debug(f"轮次排除筛选后: {mask.sum()} 条")

    return mask


def _apply_headcount_filter(
    df: pd.DataFrame, mask: pd.Series, headcount: dict
) -> pd.Series:
    """应用人员规模筛选"""
    min_count = headcount.get("min")
    max_count = headcount.get("max")

    if min_count is not None and "headcount" in df.columns:
        mask &= df["headcount"] >= min_count
        logger.debug(f"人员规模下限筛选后: {mask.sum()} 条")

    if max_count is not None and "headcount" in df.columns:
        mask &= df["headcount"] <= max_count
        logger.debug(f"人员规模上限筛选后: {mask.sum()} 条")

    return mask


def score_candidates(df: pd.DataFrame, constraints: dict[str, Any] | None = None) -> pd.DataFrame:
    """
    对候选企业进行简单打分

    打分维度:
    - 财务规模 (40%)
    - 融资轮次成熟度 (30%)
    - 交易活跃度 (30%)

    Args:
        df: 筛选后的候选企业 DataFrame
        constraints: 约束条件 (可选，用于参考目标值)

    Returns:
        添加了 score 列的 DataFrame
    """
    logger.info(f"开始打分: {len(df)} 条")

    df = df.copy()

    # 初始化分数
    df["score"] = 0.0

    # 1. 财务得分 (40分)
    if "net_profit" in df.columns:
        # 有效利润
        valid_profit = df["net_profit"].clip(lower=0)
        # 归一化到 0-40
        max_profit = valid_profit.max()
        if max_profit > 0:
            df["score_financial"] = (valid_profit / max_profit) * 40
        else:
            df["score_financial"] = 0
        df["score"] += df["score_financial"]

    # 2. 轮次成熟度 (30分)
    if "round" in df.columns:
        round_scores = {
            "Pre-IPO轮": 30,
            "D轮": 28,
            "C+轮": 26,
            "C轮": 24,
            "B+轮": 22,
            "B轮": 20,
            "A+轮": 18,
            "A轮": 16,
            "Pre-A轮": 12,
            "天使轮": 8,
            "种子轮": 4,
            "战略融资": 20,
            "定向增发": 18,
        }
        df["score_round"] = df["round"].map(round_scores).fillna(10)
        df["score"] += df["score_round"]

    # 3. 交易活跃度 (30分) - 最近交易时间越近越高
    if "days_since_deal" in df.columns:
        # 3年内 (1095天) 线性衰减
        max_days = 1095
        df["score_recency"] = ((max_days - df["days_since_deal"].clip(0, max_days)) / max_days) * 30
        df["score"] += df["score_recency"]

    # 四舍五入
    df["score"] = df["score"].round(1)

    logger.info(f"打分完成，分数范围: {df['score'].min():.1f} - {df['score'].max():.1f}")

    return df


def get_top_n(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    获取得分最高的 Top N 企业

    Args:
        df: 带有 score 列的 DataFrame
        n: 返回数量

    Returns:
        排序后的 Top N DataFrame
    """
    if "score" not in df.columns:
        logger.warning("DataFrame 中没有 score 列，直接返回前 N 条")
        return df.head(n)

    result = df.sort_values("score", ascending=False).head(n)
    logger.info(f"获取 Top {n}: 实际返回 {len(result)} 条")

    return result


def match(
    df: pd.DataFrame,
    constraints: dict[str, Any],
    top_n: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    完整的匹配流程: 筛选 -> 打分 -> Top N

    Args:
        df: 原始企业数据
        constraints: 约束条件
        top_n: 返回数量

    Returns:
        (筛选后的全部数据, Top N 数据)
    """
    # 筛选
    filtered = filter_candidates(df, constraints)

    if len(filtered) == 0:
        logger.warning("没有符合条件的企业")
        return filtered, filtered

    # 打分
    scored = score_candidates(filtered, constraints)

    # Top N
    top = get_top_n(scored, top_n)

    return scored, top


if __name__ == "__main__":
    # 测试
    from src.data_loader import load_data

    df = load_data()

    constraints = {
        "industry": {
            "keywords": ["仪器"],
        },
        "financials": {
            "net_profit_min": 1000,
        },
    }

    filtered, top = match(df, constraints, top_n=5)
    print(f"\n筛选结果: {len(filtered)} 条")
    print(f"Top 5:")
    print(top[["company_name", "industry_1", "net_profit", "round", "score"]])
