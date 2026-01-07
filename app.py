"""
AI-VC-Matching MVP - Streamlit 前端
一级市场股权匹配系统
"""
import json

import streamlit as st
import pandas as pd

from config import DEFAULT_TOP_N, get_logger, DEEPSEEK_API_KEY
from src.data_loader import load_data, get_data_summary
from src.demand_parser import parse_demand, format_constraints_summary
from src.matcher import match
from src.explainer import explain_matches, merge_explanations_with_candidates
from src.llm_client import create_llm_client

logger = get_logger(__name__)

# 页面配置
st.set_page_config(
    page_title="AI 并购匹配系统",
    page_icon="🎯",
    layout="wide",
)

# 示例需求
EXAMPLE_DEMANDS = [
    """某上市公司拟在AI、大数据、物联网等领域进行投资或并购有一定规模的企业，需求如下：
1、目标企业在北京；
2、具有较强的研发能力和自主创新能力；
3、销售规模过亿或处于初创高成长的企业可放宽；
4、非单纯软件企业。""",
    """北交所上市公司，拟并购涉及石油化工、煤化工、精细化工等领域的新材料标的，要求净利润3000万左右。""",
    """北京传统上市公司，拟并购半导体和人工智能标的，要求利润3000万以上。""",
]


@st.cache_data
def get_cached_data():
    """缓存加载的数据"""
    return load_data()


def main():
    # 标题
    st.title("🎯 一级市场股权匹配系统 MVP")
    st.caption("基于 AI 的并购标的智能匹配")

    # 侧边栏配置
    with st.sidebar:
        st.header("⚙️ 设置")

        # API Key
        api_key = st.text_input(
            "DeepSeek API Key",
            value=DEEPSEEK_API_KEY,
            type="password",
            help="输入你的 DeepSeek API Key",
        )

        # Top N
        top_n = st.slider(
            "推荐数量 (Top N)",
            min_value=3,
            max_value=20,
            value=DEFAULT_TOP_N,
            help="返回最匹配的前 N 家企业",
        )

        # 调试模式
        debug_mode = st.checkbox("调试模式", help="显示更多中间结果")

        st.divider()

        # 数据概览
        st.subheader("📊 数据概览")
        try:
            df = get_cached_data()
            st.metric("企业总数", f"{len(df)} 家")

            summary = get_data_summary(df)
            if "industry_distribution" in summary:
                top_industries = list(summary["industry_distribution"].items())[:5]
                st.caption("Top 5 行业:")
                for ind, count in top_industries:
                    st.caption(f"  • {ind}: {count}")
        except Exception as e:
            st.error(f"数据加载失败: {e}")
            return

    # 主区域
    st.subheader("📝 输入并购需求")

    # 示例需求选择
    example_idx = st.selectbox(
        "选择示例需求",
        options=[None] + list(range(len(EXAMPLE_DEMANDS))),
        format_func=lambda x: "-- 自定义输入 --" if x is None else f"示例 {x + 1}",
    )

    default_text = EXAMPLE_DEMANDS[example_idx] if example_idx is not None else ""

    demand_text = st.text_area(
        "需求描述",
        value=default_text,
        height=150,
        placeholder="请输入并购需求描述，例如：寻找高端仪器行业，净利润3000万以上，长三角地区优先...",
        label_visibility="collapsed",
    )

    # 开始匹配按钮
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        match_button = st.button("🔍 开始匹配", type="primary", use_container_width=True)

    # 处理匹配
    if match_button:
        if not api_key:
            st.error("❌ 请在侧边栏输入 API Key")
            return

        if not demand_text.strip():
            st.error("❌ 请输入需求描述")
            return

        # 创建 LLM 客户端
        try:
            llm_client = create_llm_client("deepseek", api_key=api_key)
        except ValueError as e:
            st.error(f"❌ API Key 无效: {e}")
            return

        st.divider()
        st.subheader("📊 匹配结果")

        # Step 1: AI 解析需求
        with st.spinner("🤖 AI 正在解析需求..."):
            try:
                constraints = parse_demand(demand_text, llm_client=llm_client)
            except Exception as e:
                st.error(f"❌ 需求解析失败: {e}")
                logger.exception("需求解析失败")
                return

        # 显示解析结果 (可折叠)
        with st.expander("查看 AI 解析条件", expanded=debug_mode):
            summary_text = format_constraints_summary(constraints)
            st.info(summary_text)

            if debug_mode:
                st.json(constraints)

        # Step 2: 筛选匹配
        with st.spinner("🔍 正在筛选匹配..."):
            try:
                df = get_cached_data()
                filtered, top_candidates = match(df, constraints, top_n=top_n)
            except Exception as e:
                st.error(f"❌ 匹配失败: {e}")
                logger.exception("匹配失败")
                return

        # 显示筛选结果
        st.info(f"符合条件: **{len(filtered)}** 家 / {len(df)} 家")

        if len(filtered) == 0:
            st.warning("⚠️ 没有找到符合条件的企业，请调整筛选条件")
            return

        # 显示筛选后的表格 (可折叠)
        if debug_mode:
            with st.expander("查看候选企业列表", expanded=False):
                display_cols = ["company_name", "industry_1", "industry_2", "province",
                               "net_profit", "revenue", "round", "score"]
                available_cols = [c for c in display_cols if c in top_candidates.columns]
                st.dataframe(top_candidates[available_cols], use_container_width=True)

        # Step 3: 生成理由
        with st.spinner("🤖 AI 正在生成匹配理由..."):
            try:
                explanations = explain_matches(
                    top_candidates.head(min(5, len(top_candidates))),  # 只为 Top 5 生成理由
                    constraints,
                    llm_client=llm_client,
                )
            except Exception as e:
                st.warning(f"⚠️ 理由生成失败，使用默认理由: {e}")
                explanations = []

        # 合并结果
        results = merge_explanations_with_candidates(
            top_candidates.head(min(5, len(top_candidates))),
            explanations,
        )

        # Step 4: 展示 Top 5 推荐
        st.subheader("🏆 Top 5 推荐")

        for i, result in enumerate(results, 1):
            with st.container():
                # 卡片标题
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(f"### {i}. {result['company_name']}")
                with col2:
                    if result.get("score"):
                        st.metric("匹配分", f"{result['score']:.1f}")

                # 基本信息
                info_parts = []
                if result.get("industry_1"):
                    info_parts.append(f"🏭 {result['industry_1']}")
                if result.get("industry_2"):
                    info_parts.append(f"({result['industry_2']})")
                if result.get("province"):
                    city = result.get("city", "")
                    info_parts.append(f"📍 {result['province']}{city}")
                if result.get("net_profit"):
                    info_parts.append(f"💰 净利润 {result['net_profit']:.0f}万")
                if result.get("round"):
                    info_parts.append(f"🎯 {result['round']}")

                st.caption(" | ".join(info_parts))

                # 匹配理由
                if result.get("match_reasons"):
                    st.markdown("**✅ 匹配理由:**")
                    for reason in result["match_reasons"]:
                        st.markdown(f"- {reason}")

                # 风险提示
                if result.get("risk_notes"):
                    st.markdown("**⚠️ 风险提示:**")
                    for note in result["risk_notes"]:
                        st.markdown(f"- {note}")

                st.divider()

        # 调试信息
        if debug_mode:
            with st.expander("调试信息"):
                st.json({
                    "constraints": constraints,
                    "filtered_count": len(filtered),
                    "results": results,
                })


if __name__ == "__main__":
    main()
