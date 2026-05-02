"""Streamlit entry-point — Home page with KPI cards and global filters.

Launch:
    streamlit run dashboard/dashboard/app.py

The global filter state is stored in `st.session_state` so that child pages
can read it directly without duplicating widget code.
"""

from __future__ import annotations

import sys
from pathlib import Path

_here = Path(__file__).resolve()
for _p in _here.parents:
    if (_p / "dashboard" / "paths.py").is_file():
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
        break

import streamlit as st

from dashboard.dashboard.components.api_clients import health_check_all
from dashboard.dashboard.components.data_loader import (
    apply_global_filters,
    load_posts,
    load_trend_combinations,
    load_trend_summary,
)

st.set_page_config(
    page_title="Marketing Campaign Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Marketing Campaign Analysis Dashboard")
st.caption("Integrated Analysis powered by 5-module AI pipeline")

df_all = load_posts()
df_trend = load_trend_combinations()
summary = load_trend_summary()

with st.sidebar:
    st.header("Global Filters")

    all_brands = sorted(df_all["brand_name"].replace("", None).dropna().unique())
    all_platforms = sorted(df_all["platform"].replace("", None).dropna().unique())
    all_campaigns = sorted(df_all["campaign_name"].replace("", None).dropna().unique())
    min_date = df_all["timestamp"].min().date()
    max_date = df_all["timestamp"].max().date()

    selected_brands = st.multiselect("Brand", all_brands, default=[], key="g_brands")
    selected_platforms = st.multiselect("Platform", all_platforms, default=[], key="g_platforms")
    selected_campaigns = st.multiselect("Campaign", all_campaigns, default=[], key="g_campaigns")
    date_range = st.date_input(
        "Date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="g_dates",
    )

    st.divider()
    if st.button("Check API health"):
        with st.spinner("Pinging services..."):
            health = health_check_all()
        for svc, result in health.items():
            status_tag = "[OK]" if result["status"] == "ok" else "[FAIL]"
            st.write(f"{status_tag} **{svc}**: {result['status']}")

df = apply_global_filters(
    df_all,
    selected_brands or None,
    selected_platforms or None,
    selected_campaigns or None,
    date_range if len(date_range) == 2 else None,
)

st.subheader("Key Performance Indicators")

total_posts = len(df)
avg_sentiment = df["sentiment_score"].mean() if total_posts else 0.0
avg_engagement = df["engagement_rate"].mean() if total_posts else 0.0
pos_rate = (
    (df["sentiment_label"].str.lower() == "positive").sum() / total_posts * 100
    if total_posts else 0.0
)
unique_brands = df["brand_name"].replace("", None).dropna().nunique()
unique_campaigns = df["campaign_name"].replace("", None).dropna().nunique()

col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("Total Posts", f"{total_posts:,}")
col2.metric("Avg Sentiment", f"{avg_sentiment:.3f}")
col3.metric("Avg Engagement Rate", f"{avg_engagement:.2%}")
col4.metric("Positive Rate", f"{pos_rate:.1f}%")
col5.metric("Brands", unique_brands)
col6.metric("Campaigns", unique_campaigns)

st.divider()

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Post Volume by Platform")
    vol_by_platform = (
        df.groupby("platform").size().reset_index(name="count").sort_values("count", ascending=False)
    )
    if not vol_by_platform.empty:
        from dashboard.dashboard.components.charts import bar_chart
        st.plotly_chart(
            bar_chart(vol_by_platform, "platform", "count", title="Posts per Platform"),
            use_container_width=True,
        )
    else:
        st.info("No data for current filters.")

with col_right:
    st.subheader("Sentiment Distribution")
    sentiment_dist = (
        df["sentiment_label"]
        .replace("", None)
        .dropna()
        .value_counts()
        .reset_index()
        .rename(columns={"index": "label", "count": "count", "sentiment_label": "label"})
    )
    if len(sentiment_dist) > 0:
        from dashboard.dashboard.components.charts import pie_chart
        st.plotly_chart(
            pie_chart(sentiment_dist, "label", "count", title="Sentiment Split"),
            use_container_width=True,
        )
    else:
        st.info("No sentiment data available.")

st.divider()
st.subheader("Weekly Post Volume Trend")
weekly = (
    df.groupby("week_start")
    .size()
    .reset_index(name="post_count")
    .sort_values("week_start")
)
if not weekly.empty:
    from dashboard.dashboard.components.charts import line_time_series
    st.plotly_chart(
        line_time_series(weekly, "week_start", "post_count", title="Weekly Post Volume"),
        use_container_width=True,
    )

st.divider()

with st.expander("Trend Report Summary", expanded=False):
    kf = summary.get("key_findings", {})
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Combinations", f"{kf.get('total_combinations', 0):,}")
    c2.metric("High Risk", f"{kf.get('high_risk_count', 0):,}")
    c3.metric("High Opportunity", f"{kf.get('high_opportunity_count', 0):,}")
    st.caption("Source: Wang Yining predictive_analysis_report.txt")

st.sidebar.divider()
st.sidebar.caption("Navigate using the pages menu above.")
