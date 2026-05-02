"""Page 2: Campaign Analysis.

Post volume / sentiment aggregated by campaign phase (Pre-Launch / Launch / Post-Launch),
engagement heatmap (campaign × platform), and per-campaign metrics table.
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

import pandas as pd
import streamlit as st

from dashboard.dashboard.components.charts import bar_chart, heatmap, stacked_bar
from dashboard.dashboard.components.data_loader import (
    apply_global_filters,
    load_posts,
)

st.set_page_config(page_title="Campaign Analysis", layout="wide")
st.title("Campaign Analysis")

df_all = load_posts()

with st.sidebar:
    st.header("Filters")
    all_brands = sorted(df_all["brand_name"].replace("", None).dropna().unique())
    brands = st.multiselect("Brand", all_brands)
    all_phases = sorted(df_all["campaign_phase"].replace("", None).dropna().unique())
    phases = st.multiselect("Campaign Phase", all_phases)
    min_date, max_date = df_all["timestamp"].min().date(), df_all["timestamp"].max().date()
    date_range = st.date_input("Date range", value=(min_date, max_date))

df = apply_global_filters(df_all, brands or None, None, None, date_range if len(date_range) == 2 else None)
if phases:
    df = df[df["campaign_phase"].isin(phases)]

if df.empty:
    st.warning("No data matches the current filters.")
    st.stop()

tab_phase, tab_heat, tab_table = st.tabs(["Phase Funnel", "Engagement Heatmap", "Campaign Table"])

with tab_phase:
    col_l, col_r = st.columns(2)
    with col_l:
        phase_vol = df.groupby("campaign_phase").size().reset_index(name="post_count")
        st.plotly_chart(bar_chart(phase_vol, "campaign_phase", "post_count", title="Post Volume by Phase"), use_container_width=True)
    with col_r:
        phase_sent = (
            df.groupby(["campaign_phase", "sentiment_label"])
            .size()
            .reset_index(name="count")
        )
        st.plotly_chart(stacked_bar(phase_sent, "campaign_phase", "count", "sentiment_label", "Sentiment by Phase"), use_container_width=True)

with tab_heat:
    pivot = df.groupby(["campaign_name", "platform"])["engagement_rate"].mean().unstack(fill_value=0)
    if not pivot.empty:
        st.plotly_chart(heatmap(pivot, "Avg Engagement Rate (campaign × platform)", colorscale="Blues"), use_container_width=True)
    else:
        st.info("Insufficient data for heatmap.")

with tab_table:
    campaign_metrics = (
        df.groupby("campaign_name")
        .agg(
            posts=("text_content", "count"),
            avg_sentiment=("sentiment_score", "mean"),
            avg_engagement=("engagement_rate", "mean"),
            avg_likes=("likes_count", "mean"),
            avg_shares=("shares_count", "mean"),
            avg_comments=("comments_count", "mean"),
        )
        .round(4)
        .sort_values("posts", ascending=False)
        .reset_index()
    )
    st.dataframe(campaign_metrics, use_container_width=True, height=450)
    st.download_button(
        "Download CSV",
        campaign_metrics.to_csv(index=False),
        file_name="campaign_metrics.csv",
        mime="text/csv",
    )
