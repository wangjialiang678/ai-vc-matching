"""
matcher 模块测试
"""
import pytest
import pandas as pd
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.matcher import (
    filter_candidates,
    score_candidates,
    get_top_n,
    match,
    _apply_industry_filter,
    _apply_region_filter,
    _apply_financial_filter,
)


@pytest.fixture
def sample_df():
    """创建测试数据"""
    return pd.DataFrame({
        "company_name": ["公司A", "公司B", "公司C", "公司D", "公司E"],
        "industry_1": ["电子信息", "医疗健康", "电子信息", "先进制造", "电子信息"],
        "industry_2": ["AI", "医疗器械", "大数据", "仪器仪表", "物联网"],
        "province": ["北京市", "上海市", "广东省", "江苏省", "北京市"],
        "city": ["海淀区", "浦东新区", "深圳市", "苏州市", "朝阳区"],
        "net_profit": [5000, 2000, 3000, -500, 4000],
        "revenue": [20000, 8000, 15000, -500, 18000],
        "round": ["B轮", "A轮", "C轮", "天使轮", "A+轮"],
        "headcount": [200, 50, 150, 10, 100],
        "days_since_deal": [100, 500, 200, 800, 300],
    })


class TestFilterCandidates:
    """测试筛选功能"""

    def test_filter_by_industry_keywords(self, sample_df):
        """测试行业关键词筛选"""
        constraints = {
            "industry": {"keywords": ["AI", "大数据"]},
        }

        result = filter_candidates(sample_df, constraints)

        assert len(result) == 2
        assert "公司A" in result["company_name"].values
        assert "公司C" in result["company_name"].values

    def test_filter_by_primary_industry(self, sample_df):
        """测试一级行业筛选"""
        constraints = {
            "industry": {"primary": ["电子信息"]},
        }

        result = filter_candidates(sample_df, constraints)

        assert len(result) == 3
        assert all(result["industry_1"] == "电子信息")

    def test_filter_by_province(self, sample_df):
        """测试省份筛选"""
        constraints = {
            "region": {"provinces": ["北京市"]},
        }

        result = filter_candidates(sample_df, constraints)

        assert len(result) == 2
        assert all(result["province"] == "北京市")

    def test_filter_by_net_profit_min(self, sample_df):
        """测试净利润下限筛选"""
        constraints = {
            "financials": {"net_profit_min": 3000},
        }

        result = filter_candidates(sample_df, constraints)

        # 公司A(5000), 公司C(3000), 公司E(4000), 公司D(-500无效数据不筛)
        assert len(result) >= 3

    def test_filter_by_round(self, sample_df):
        """测试轮次筛选"""
        constraints = {
            "round": {"include": ["A轮", "B轮"]},
        }

        result = filter_candidates(sample_df, constraints)

        assert len(result) == 2
        assert set(result["round"].values) == {"A轮", "B轮"}

    def test_filter_combined(self, sample_df):
        """测试组合筛选"""
        constraints = {
            "industry": {"primary": ["电子信息"]},
            "region": {"provinces": ["北京市"]},
        }

        result = filter_candidates(sample_df, constraints)

        assert len(result) == 2
        assert all(result["industry_1"] == "电子信息")
        assert all(result["province"] == "北京市")

    def test_filter_empty_constraints(self, sample_df):
        """测试空约束"""
        result = filter_candidates(sample_df, {})

        assert len(result) == len(sample_df)

    def test_filter_no_match(self, sample_df):
        """测试无匹配结果"""
        constraints = {
            "industry": {"primary": ["不存在的行业"]},
        }

        result = filter_candidates(sample_df, constraints)

        assert len(result) == 0


class TestScoreCandidates:
    """测试打分功能"""

    def test_score_basic(self, sample_df):
        """测试基本打分"""
        result = score_candidates(sample_df)

        assert "score" in result.columns
        assert "score_financial" in result.columns
        assert "score_round" in result.columns
        assert "score_recency" in result.columns

    def test_score_range(self, sample_df):
        """测试分数范围"""
        result = score_candidates(sample_df)

        # 分数应该在合理范围内
        assert result["score"].min() >= 0
        assert result["score"].max() <= 100

    def test_score_ordering(self, sample_df):
        """测试高利润高轮次应该得分更高"""
        result = score_candidates(sample_df)

        # 公司A: 利润最高(5000), B轮 -> 应该得分较高
        company_a_score = result[result["company_name"] == "公司A"]["score"].values[0]
        # 公司D: 利润无效(-500), 天使轮 -> 应该得分较低
        company_d_score = result[result["company_name"] == "公司D"]["score"].values[0]

        assert company_a_score > company_d_score


class TestGetTopN:
    """测试 Top N 功能"""

    def test_get_top_n_basic(self, sample_df):
        """测试基本 Top N"""
        scored = score_candidates(sample_df)
        result = get_top_n(scored, n=3)

        assert len(result) == 3

    def test_get_top_n_ordering(self, sample_df):
        """测试 Top N 排序"""
        scored = score_candidates(sample_df)
        result = get_top_n(scored, n=3)

        scores = result["score"].values
        assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))

    def test_get_top_n_more_than_available(self, sample_df):
        """测试请求数量大于可用数量"""
        scored = score_candidates(sample_df)
        result = get_top_n(scored, n=100)

        assert len(result) == len(sample_df)


class TestMatch:
    """测试完整匹配流程"""

    def test_match_basic(self, sample_df):
        """测试基本匹配流程"""
        constraints = {
            "industry": {"primary": ["电子信息"]},
        }

        filtered, top = match(sample_df, constraints, top_n=2)

        assert len(filtered) == 3
        assert len(top) == 2
        assert "score" in top.columns

    def test_match_no_results(self, sample_df):
        """测试无匹配结果"""
        constraints = {
            "industry": {"primary": ["不存在"]},
        }

        filtered, top = match(sample_df, constraints, top_n=5)

        assert len(filtered) == 0
        assert len(top) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
