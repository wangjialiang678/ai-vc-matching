"""
demand_parser 模块测试
"""
import pytest
from unittest.mock import Mock, patch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.demand_parser import (
    parse_demand,
    _validate_constraints,
    _merge_with_defaults,
    _ensure_list,
    _ensure_number,
    format_constraints_summary,
    DEFAULT_CONSTRAINTS,
)


class TestValidateConstraints:
    """测试约束验证"""

    def test_validate_complete_constraints(self):
        """测试完整约束的验证"""
        raw = {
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
            "summary": "测试需求",
        }

        result = _validate_constraints(raw)

        assert result["industry"]["keywords"] == ["AI", "大数据"]
        assert result["industry"]["primary"] == ["电子信息"]
        assert result["region"]["provinces"] == ["北京市"]
        assert result["financials"]["net_profit_min"] == 3000
        assert result["summary"] == "测试需求"

    def test_validate_empty_constraints(self):
        """测试空约束的验证"""
        result = _validate_constraints({})

        assert result["industry"]["keywords"] == []
        assert result["region"]["provinces"] == []
        assert result["financials"]["net_profit_min"] is None

    def test_validate_invalid_types(self):
        """测试无效类型的处理"""
        raw = {
            "industry": {
                "keywords": "单个字符串",  # 应该是列表
            },
            "financials": {
                "net_profit_min": "不是数字",  # 应该是数字
            },
        }

        result = _validate_constraints(raw)

        # 单个字符串应该被转换为列表
        assert result["industry"]["keywords"] == ["单个字符串"]
        # 无效数字应该变成 None
        assert result["financials"]["net_profit_min"] is None


class TestMergeWithDefaults:
    """测试默认值合并"""

    def test_merge_partial(self):
        """测试部分约束与默认值合并"""
        partial = {
            "industry": {
                "keywords": ["AI"],
            },
        }

        result = _merge_with_defaults(partial)

        # 应该有 keywords
        assert result["industry"]["keywords"] == ["AI"]
        # 其他字段应该有默认值
        assert result["financials"]["net_profit_min"] is None
        assert result["other_requirements"] == []

    def test_merge_empty(self):
        """测试空约束与默认值合并"""
        result = _merge_with_defaults({})
        assert result == DEFAULT_CONSTRAINTS


class TestEnsureList:
    """测试列表转换"""

    def test_none_to_list(self):
        assert _ensure_list(None) == []

    def test_list_unchanged(self):
        assert _ensure_list([1, 2, 3]) == [1, 2, 3]

    def test_single_value_to_list(self):
        assert _ensure_list("single") == ["single"]


class TestEnsureNumber:
    """测试数字转换"""

    def test_none_unchanged(self):
        assert _ensure_number(None) is None

    def test_int_to_float(self):
        assert _ensure_number(100) == 100.0

    def test_float_unchanged(self):
        assert _ensure_number(100.5) == 100.5

    def test_string_number(self):
        assert _ensure_number("100") == 100.0

    def test_invalid_string(self):
        assert _ensure_number("not a number") is None


class TestFormatConstraintsSummary:
    """测试格式化摘要"""

    def test_format_complete(self):
        """测试完整约束的格式化"""
        constraints = {
            "industry": {
                "keywords": ["AI", "大数据"],
                "primary": ["电子信息"],
            },
            "region": {
                "provinces": ["北京市"],
            },
            "financials": {
                "net_profit_min": 3000,
                "revenue_min": 10000,
            },
            "round": {
                "include": ["A轮", "B轮"],
            },
        }

        result = format_constraints_summary(constraints)

        assert "AI" in result
        assert "北京市" in result
        assert "3000" in result
        assert "A轮" in result

    def test_format_empty(self):
        """测试空约束的格式化"""
        result = format_constraints_summary({})
        assert result == "无特定条件"


class TestParseDemandWithMock:
    """使用 Mock 测试需求解析"""

    def test_parse_demand_success(self):
        """测试正常解析"""
        mock_client = Mock()
        mock_client.chat_json.return_value = {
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
            "summary": "寻找北京AI领域公司",
        }

        result = parse_demand("测试需求", llm_client=mock_client)

        assert result["industry"]["keywords"] == ["AI", "大数据"]
        assert result["region"]["provinces"] == ["北京市"]
        assert result["financials"]["net_profit_min"] == 3000
        mock_client.chat_json.assert_called_once()

    def test_parse_demand_json_error(self):
        """测试 JSON 解析错误的处理"""
        mock_client = Mock()
        mock_client.chat_json.side_effect = ValueError("JSON 解析失败")

        result = parse_demand("测试需求", llm_client=mock_client)

        # 应该返回默认结构
        assert result == DEFAULT_CONSTRAINTS


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
