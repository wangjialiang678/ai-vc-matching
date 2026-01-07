"""
explainer 模块测试
"""
import pytest
import pandas as pd
from unittest.mock import Mock
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.explainer import (
    explain_matches,
    _prepare_candidates_data,
    _format_demand_summary,
    _validate_explanations,
    _generate_fallback_explanations,
    merge_explanations_with_candidates,
)


@pytest.fixture
def sample_candidates():
    """创建测试候选企业数据"""
    return pd.DataFrame({
        "company_name": ["公司A", "公司B", "公司C"],
        "industry_1": ["电子信息", "医疗健康", "先进制造"],
        "industry_2": ["AI", "医疗器械", "仪器仪表"],
        "province": ["北京市", "上海市", "广东省"],
        "city": ["海淀区", "浦东新区", "深圳市"],
        "net_profit": [5000, 2000, -500],
        "revenue": [20000, 8000, -500],
        "round": ["B轮", "A轮", "天使轮"],
        "headcount": [200, 50, 10],
        "score": [85.5, 72.3, 45.0],
    })


@pytest.fixture
def sample_constraints():
    """创建测试约束条件"""
    return {
        "industry": {
            "keywords": ["AI", "大数据"],
            "primary": ["电子信息"],
        },
        "region": {
            "provinces": ["北京市"],
        },
        "financials": {
            "net_profit_min": 3000,
        },
        "summary": "寻找北京AI领域，净利润3000万以上的企业",
    }


class TestPrepareCandidatesData:
    """测试候选数据准备"""

    def test_basic_preparation(self, sample_candidates):
        """测试基本数据准备"""
        result = _prepare_candidates_data(sample_candidates)

        assert len(result) == 3
        assert result[0]["company_name"] == "公司A"
        assert result[0]["industry_1"] == "电子信息"
        assert result[0]["score"] == 85.5

    def test_skip_invalid_financial(self, sample_candidates):
        """测试跳过无效财务数据"""
        result = _prepare_candidates_data(sample_candidates)

        # 公司C 的财务数据为负，应该被跳过
        company_c = result[2]
        assert "net_profit" not in company_c
        assert "revenue" not in company_c


class TestFormatDemandSummary:
    """测试需求摘要格式化"""

    def test_full_summary(self, sample_constraints):
        """测试完整摘要格式化"""
        result = _format_demand_summary(sample_constraints)

        assert "北京" in result
        assert "AI" in result
        assert "3000" in result
        assert "寻找" in result

    def test_empty_constraints(self):
        """测试空约束"""
        result = _format_demand_summary({})
        assert result == "未指定具体要求"

    def test_partial_constraints(self):
        """测试部分约束"""
        constraints = {
            "industry": {"keywords": ["AI"]},
        }
        result = _format_demand_summary(constraints)
        assert "AI" in result


class TestValidateExplanations:
    """测试理由验证"""

    def test_valid_explanations(self, sample_candidates):
        """测试有效理由验证"""
        explanations = [
            {
                "company_name": "公司A",
                "match_reasons": ["理由1", "理由2"],
                "risk_notes": ["风险1"],
            },
            {
                "company_name": "公司B",
                "match_reasons": ["理由1"],
                "risk_notes": [],
            },
        ]

        result = _validate_explanations(explanations, sample_candidates)

        assert len(result) == 2
        assert result[0]["company_name"] == "公司A"
        assert len(result[0]["match_reasons"]) == 2

    def test_filter_unknown_companies(self, sample_candidates):
        """测试过滤未知公司"""
        explanations = [
            {"company_name": "公司A", "match_reasons": ["理由1"], "risk_notes": []},
            {"company_name": "不存在的公司", "match_reasons": ["理由1"], "risk_notes": []},
        ]

        result = _validate_explanations(explanations, sample_candidates)

        assert len(result) == 1
        assert result[0]["company_name"] == "公司A"

    def test_handle_non_list(self, sample_candidates):
        """测试处理非列表输入"""
        explanations = {
            "company_name": "公司A",
            "match_reasons": ["理由1"],
            "risk_notes": [],
        }

        result = _validate_explanations(explanations, sample_candidates)

        assert len(result) == 1


class TestGenerateFallbackExplanations:
    """测试后备理由生成"""

    def test_basic_fallback(self, sample_candidates):
        """测试基本后备理由"""
        result = _generate_fallback_explanations(sample_candidates)

        assert len(result) == 3
        assert all("match_reasons" in r for r in result)
        assert all("risk_notes" in r for r in result)

    def test_small_company_risk(self, sample_candidates):
        """测试小规模公司风险提示"""
        result = _generate_fallback_explanations(sample_candidates)

        # 公司C 人员规模 10，应该有风险提示
        company_c = [r for r in result if r["company_name"] == "公司C"][0]
        assert any("规模" in note for note in company_c["risk_notes"])


class TestMergeExplanationsWithCandidates:
    """测试理由与候选合并"""

    def test_basic_merge(self, sample_candidates):
        """测试基本合并"""
        explanations = [
            {"company_name": "公司A", "match_reasons": ["理由1"], "risk_notes": ["风险1"]},
            {"company_name": "公司B", "match_reasons": ["理由2"], "risk_notes": []},
        ]

        result = merge_explanations_with_candidates(sample_candidates, explanations)

        assert len(result) == 3

        # 检查公司A
        company_a = [r for r in result if r["company_name"] == "公司A"][0]
        assert company_a["match_reasons"] == ["理由1"]
        assert company_a["risk_notes"] == ["风险1"]
        assert company_a["net_profit"] == 5000
        assert company_a["score"] == 85.5

        # 检查公司C (无理由)
        company_c = [r for r in result if r["company_name"] == "公司C"][0]
        assert company_c["match_reasons"] == []
        assert company_c["net_profit"] is None  # 负值应为 None


class TestExplainMatchesWithMock:
    """使用 Mock 测试理由生成"""

    def test_explain_success(self, sample_candidates, sample_constraints):
        """测试正常生成"""
        mock_client = Mock()
        mock_client.chat_json.return_value = [
            {
                "company_name": "公司A",
                "match_reasons": ["AI行业契合度高", "财务指标优秀"],
                "risk_notes": [],
            },
            {
                "company_name": "公司B",
                "match_reasons": ["发展潜力大"],
                "risk_notes": ["规模较小"],
            },
        ]

        result = explain_matches(sample_candidates, sample_constraints, llm_client=mock_client)

        assert len(result) == 2
        mock_client.chat_json.assert_called_once()

    def test_explain_empty_candidates(self, sample_constraints):
        """测试空候选列表"""
        empty_df = pd.DataFrame()
        result = explain_matches(empty_df, sample_constraints)

        assert result == []

    def test_explain_llm_error(self, sample_candidates, sample_constraints):
        """测试 LLM 错误处理"""
        mock_client = Mock()
        mock_client.chat_json.side_effect = ValueError("JSON 解析失败")

        result = explain_matches(sample_candidates, sample_constraints, llm_client=mock_client)

        # 应该返回后备理由
        assert len(result) == 3
        assert all("match_reasons" in r for r in result)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
