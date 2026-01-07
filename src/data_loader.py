"""
数据加载模块
- 加载 Excel 数据
- 字段重命名 (支持灵活列名)
- 数据预处理
"""
from pathlib import Path

import pandas as pd

from config import DATA_FILE, get_logger

logger = get_logger(__name__)

# 必需的内部字段名
REQUIRED_FIELDS = ["company_name", "industry_1"]

# 字段映射表: 内部字段名 -> 可能的原始列名列表 (按优先级排序)
# 系统会自动匹配第一个存在的列名
COLUMN_ALIASES = {
    "company_name": ["企业名称", "公司名称", "名称", "company_name"],
    "credit_code": ["统一社会信用代码", "信用代码", "credit_code"],
    "founded_date": ["成立日期", "成立时间", "founded_date"],
    "status": ["企业状态", "状态", "status"],
    "entity_type": ["主体类型", "企业类型", "entity_type"],
    "company_size": ["企业规模", "企业规模(模拟)", "规模", "company_size"],
    "industry_1": ["行业一级", "行业一级(融资库)", "一级行业", "行业", "industry_1"],
    "industry_2": ["行业二级", "行业二级(融资库)", "二级行业", "细分行业", "industry_2"],
    "region": ["地区", "地区(融资库)", "所在地", "区域", "region"],
    "last_deal_date": ["最近交易时间", "最近交易时间(融资库)", "最近融资时间", "last_deal_date"],
    "round": ["最近轮次", "最近轮次(融资库)", "融资轮次", "轮次", "round"],
    "deal_amount_text": ["最近交易金额", "最近交易金额文本(融资库)", "融资金额", "deal_amount_text"],
    "headcount": ["人员规模", "员工数", "员工人数", "headcount"],
    "net_profit": ["净利润", "净利润(万元)", "net_profit"],
    "gross_profit": ["利润总额", "gross_profit"],
    "total_assets": ["资产总额", "资产总额(万元)", "总资产", "total_assets"],
    "total_debt": ["负债总额", "负债总额(万元)", "总负债", "total_debt"],
    "revenue": ["营业总收入", "营业收入", "营业收入(万元)", "营收", "revenue"],
    "main_revenue": ["主营业务收入", "主营收入", "main_revenue"],
    "equity": ["所有者权益合计", "所有者权益", "净资产", "equity"],
    "tax": ["纳税总额", "纳税总额(万元)", "纳税额", "tax"],
    # 新增字段
    "rd_investment": ["研发投入", "研发投入(万元)", "研发费用", "rd_investment"],
    "growth_rate": ["近三年复合增长率", "复合增长率", "增长率", "growth_rate"],
    "is_bse_listed": ["是否北交所上市", "北交所上市", "is_bse_listed"],
    "is_neeq_listed": ["是否新三板挂牌", "新三板挂牌", "is_neeq_listed"],
    "notes": ["备注", "notes"],
}


def _build_column_mapping(df_columns: list[str]) -> dict[str, str]:
    """
    根据 DataFrame 的实际列名构建映射表

    Args:
        df_columns: DataFrame 的列名列表

    Returns:
        原始列名 -> 内部字段名 的映射字典
    """
    mapping = {}
    df_columns_set = set(df_columns)

    for internal_name, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in df_columns_set:
                mapping[alias] = internal_name
                logger.debug(f"列映射: {alias} -> {internal_name}")
                break

    return mapping


def load_data(file_path: str | Path | None = None) -> pd.DataFrame:
    """
    加载数据文件

    支持灵活的列名，系统会自动识别常见的列名变体。

    Args:
        file_path: Excel 文件路径 (默认使用配置中的路径)

    Returns:
        加载并预处理后的 DataFrame
    """
    file_path = Path(file_path) if file_path else DATA_FILE

    logger.info(f"加载数据: {file_path}")

    if not file_path.exists():
        raise FileNotFoundError(f"数据文件不存在: {file_path}")

    # 读取 Excel
    df = pd.read_excel(file_path)
    logger.info(f"原始数据: {len(df)} 行, {len(df.columns)} 列")
    logger.debug(f"原始列名: {list(df.columns)}")

    # 自动构建列名映射
    column_mapping = _build_column_mapping(list(df.columns))

    # 重命名列
    df = df.rename(columns=column_mapping)
    logger.info(f"识别到的字段: {list(column_mapping.values())}")

    # 检查必需字段
    missing_fields = [f for f in REQUIRED_FIELDS if f not in df.columns]
    if missing_fields:
        logger.warning(f"缺少必需字段: {missing_fields}")
        logger.warning(f"请确保数据文件包含以下列之一: {[COLUMN_ALIASES[f] for f in missing_fields]}")

    # 预处理
    df = _preprocess(df)

    logger.info(f"预处理后数据: {len(df)} 行")
    return df


def _preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    数据预处理

    - 处理缺失值标记 (-500 表示无数据)
    - 提取省份和城市
    - 计算派生字段
    """
    df = df.copy()

    # 处理负值 (原数据中 -500 等负值表示无数据)
    financial_cols = [
        "net_profit", "gross_profit", "total_assets", "total_debt",
        "revenue", "main_revenue", "equity", "tax"
    ]
    for col in financial_cols:
        if col in df.columns:
            # 保留原值，但标记无效数据
            df[f"{col}_valid"] = df[col] >= 0

    # 提取省份和城市
    if "region" in df.columns:
        # 检查是否包含分隔符
        if df["region"].str.contains("-", na=False).any():
            # 格式: "省份-城市"
            region_split = df["region"].str.split("-", n=1, expand=True)
            df["province"] = region_split[0] if 0 in region_split.columns else None
            df["city"] = region_split[1] if 1 in region_split.columns else None
        else:
            # 格式: 直接是城市名，如"兰州市"
            df["city"] = df["region"]
            df["province"] = df["region"]  # 用城市名作为省份，方便筛选

    # 计算交易距今天数
    if "last_deal_date" in df.columns:
        df["days_since_deal"] = (pd.Timestamp.now() - df["last_deal_date"]).dt.days

    # 计算负债率
    if "total_debt" in df.columns and "total_assets" in df.columns:
        # 避免除零
        df["debt_ratio"] = df["total_debt"] / df["total_assets"].replace(0, float("nan"))

    return df


def get_data_summary(df: pd.DataFrame) -> dict:
    """
    获取数据摘要统计

    Args:
        df: DataFrame

    Returns:
        摘要信息字典
    """
    summary = {
        "total_count": len(df),
        "columns": list(df.columns),
    }

    # 行业分布
    if "industry_1" in df.columns:
        summary["industry_distribution"] = df["industry_1"].value_counts().to_dict()

    # 轮次分布
    if "round" in df.columns:
        summary["round_distribution"] = df["round"].value_counts().to_dict()

    # 地区分布 (Top 10)
    if "province" in df.columns:
        summary["province_distribution"] = df["province"].value_counts().head(10).to_dict()

    # 财务统计
    if "net_profit" in df.columns:
        valid_profits = df[df["net_profit"] >= 0]["net_profit"]
        summary["net_profit_stats"] = {
            "count": len(valid_profits),
            "mean": valid_profits.mean(),
            "median": valid_profits.median(),
            "min": valid_profits.min(),
            "max": valid_profits.max(),
        }

    return summary


if __name__ == "__main__":
    # 测试加载
    df = load_data()
    print(f"加载成功: {len(df)} 行")
    print(f"列: {list(df.columns)}")
    print(f"\n前 5 行:")
    print(df.head())
