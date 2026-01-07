"""
data_loader 模块测试
"""
import pytest
import pandas as pd
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_loader import load_data, _preprocess, get_data_summary, COLUMN_MAPPING


class TestLoadData:
    """测试数据加载"""

    def test_load_data_success(self):
        """测试正常加载数据"""
        df = load_data()

        # 验证基本属性
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

        # 验证列名已重命名
        assert "company_name" in df.columns
        assert "industry_1" in df.columns
        assert "net_profit" in df.columns

        # 验证原始列名不存在
        assert "企业名称" not in df.columns

    def test_load_data_file_not_found(self):
        """测试文件不存在的情况"""
        with pytest.raises(FileNotFoundError):
            load_data("/nonexistent/path/data.xlsx")


class TestPreprocess:
    """测试数据预处理"""

    def test_province_city_extraction(self):
        """测试省份和城市提取"""
        df = pd.DataFrame({
            "region": ["广东省-深圳市", "北京市-海淀区", "江苏省-苏州市"]
        })

        result = _preprocess(df)

        assert "province" in result.columns
        assert "city" in result.columns
        assert result["province"].tolist() == ["广东省", "北京市", "江苏省"]
        assert result["city"].tolist() == ["深圳市", "海淀区", "苏州市"]

    def test_financial_valid_flag(self):
        """测试财务数据有效性标记"""
        df = pd.DataFrame({
            "net_profit": [1000, -500, 0, 500],
            "revenue": [5000, -500, 100, -1],
        })

        result = _preprocess(df)

        assert "net_profit_valid" in result.columns
        assert result["net_profit_valid"].tolist() == [True, False, True, True]
        assert result["revenue_valid"].tolist() == [True, False, True, False]

    def test_debt_ratio_calculation(self):
        """测试负债率计算"""
        df = pd.DataFrame({
            "total_debt": [100, 200, 0],
            "total_assets": [500, 400, 0],
        })

        result = _preprocess(df)

        assert "debt_ratio" in result.columns
        assert result["debt_ratio"].iloc[0] == pytest.approx(0.2)
        assert result["debt_ratio"].iloc[1] == pytest.approx(0.5)
        assert pd.isna(result["debt_ratio"].iloc[2])  # 除零返回 NaN


class TestGetDataSummary:
    """测试数据摘要"""

    def test_summary_structure(self):
        """测试摘要结构"""
        df = load_data()
        summary = get_data_summary(df)

        assert "total_count" in summary
        assert "columns" in summary
        assert summary["total_count"] == len(df)

    def test_summary_distributions(self):
        """测试分布统计"""
        df = load_data()
        summary = get_data_summary(df)

        assert "industry_distribution" in summary
        assert isinstance(summary["industry_distribution"], dict)

        assert "round_distribution" in summary
        assert isinstance(summary["round_distribution"], dict)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
