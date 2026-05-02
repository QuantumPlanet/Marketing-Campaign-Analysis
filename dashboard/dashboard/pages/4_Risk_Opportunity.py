"""Page 4: Risk / Opportunity Explorer (Wang Yining's precomputed trend combinations).

Displays the top-N high-risk / high-opportunity brand×product×platform×campaign
combinations from trend_combinations.csv, plus a bubble chart (x=abs_sentiment,
y=combined_volume, size=abs_sentiment, colour=brand).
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

from dashboard.dashboard.components.charts import scatter_bubble
from dashboard.dashboard.components.data_loader import (
    load_trend_combinations,
    load_trend_summary,
)

st.set_page_config(page_title="Risk & Opportunity", layout="wide")
st.title("Risk & Opportunity Combinations")
st.caption("Source: Wang Yining's Trend Prediction model — precomputed lookups")

df = load_trend_combinations()
summary = load_trend_summary()

with st.sidebar:
    st.header("Filters")
    all_brands = sorted(df["brand"].unique())
    all_platforms = sorted(df["platform"].unique())
    brands = st.multiselect("Brand", all_brands)
    platforms = st.multiselect("Platform", all_platforms)
    top_n = st.slider("Show top N rows", 10, 200, 50)
    category = st.radio("Category", ["HIGH_RISK", "HIGH_OPPORTUNITY", "Both"], index=2)

df_f = df.copy()
if brands:
    df_f = df_f[df_f["brand"].isin(brands)]
if platforms:
    df_f = df_f[df_f["platform"].isin(platforms)]
if category != "Both":
    df_f = df_f[df_f["category"] == category]

tab_risk, tab_opp, tab_bubble = st.tabs(["High Risk", "High Opportunity", "Bubble Chart"])

with tab_risk:
    risk = df_f[df_f["category"] == "HIGH_RISK"].sort_values("combined_volume", ascending=False).head(top_n)
    st.dataframe(risk[["brand", "product", "platform", "campaign", "brand_sentiment",
                        "product_sentiment", "campaign_sentiment", "combined_volume"]].reset_index(drop=True),
                 use_container_width=True, height=450)
    st.download_button("Download High Risk CSV", risk.to_csv(index=False), "high_risk.csv", "text/csv")

with tab_opp:
    opp = df_f[df_f["category"] == "HIGH_OPPORTUNITY"].sort_values("combined_volume", ascending=False).head(top_n)
    st.dataframe(opp[["brand", "product", "platform", "campaign", "brand_sentiment",
                       "product_sentiment", "campaign_sentiment", "combined_volume"]].reset_index(drop=True),
                 use_container_width=True, height=450)
    st.download_button("Download High Opportunity CSV", opp.to_csv(index=False), "high_opp.csv", "text/csv")

with tab_bubble:
    bubble_df = df_f.copy()
    bubble_df["abs_sentiment"] = bubble_df[["brand_sentiment", "product_sentiment", "campaign_sentiment"]].abs().sum(axis=1).clip(lower=0.001)
    bubble_df["label"] = bubble_df["brand"] + " / " + bubble_df["product"]
    fig = scatter_bubble(
        bubble_df.head(top_n),
        x_col="brand_sentiment",
        y_col="combined_volume",
        size_col="abs_sentiment",
        color_col="category",
        hover_name="label",
        title="Risk vs Volume Bubble Chart",
    )
    st.plotly_chart(fig, use_container_width=True)

with st.expander("Model Performance Summary"):
    import pandas as pd
    mp = summary.get("model_performance", [])
    if mp:
        st.dataframe(pd.DataFrame(mp), use_container_width=True)
    thr = summary.get("thresholds", {})
    if thr:
        st.json(thr)
