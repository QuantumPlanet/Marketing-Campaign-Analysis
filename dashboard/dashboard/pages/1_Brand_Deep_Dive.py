"""Page 1: Brand Deep Dive.

Time-series of post volume / sentiment / engagement rate per brand,
platform pie chart, and a keyword wordcloud sourced from Fan Zeyu's API.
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

from dashboard.dashboard.components.api_clients import extract_keywords
from dashboard.dashboard.components.charts import (
    line_time_series,
    pie_chart,
    wordcloud_figure,
)
from dashboard.dashboard.components.data_loader import (
    apply_global_filters,
    load_posts,
)

st.set_page_config(page_title="Brand Deep Dive", layout="wide")
st.title("Brand Deep Dive")

df_all = load_posts()

with st.sidebar:
    st.header("Filters")
    all_brands = sorted(df_all["brand_name"].replace("", None).dropna().unique())
    brands = st.multiselect("Brand", all_brands, default=all_brands[:3] if len(all_brands) >= 3 else all_brands)
    platforms = st.multiselect("Platform", sorted(df_all["platform"].replace("", None).dropna().unique()))
    min_date, max_date = df_all["timestamp"].min().date(), df_all["timestamp"].max().date()
    date_range = st.date_input("Date range", value=(min_date, max_date))

df = apply_global_filters(df_all, brands or None, platforms or None, None, date_range if len(date_range) == 2 else None)

if df.empty:
    st.warning("No data matches the current filters.")
    st.stop()

tab_ts, tab_pie, tab_kw = st.tabs(["Time Series", "Platform Mix", "Keyword Cloud"])

with tab_ts:
    metric = st.radio("Metric", ["post_volume", "sentiment_score", "engagement_rate"], horizontal=True)

    if metric == "post_volume":
        ts = df.groupby(["week_start", "brand_name"]).size().reset_index(name="value")
        title = "Weekly Post Volume by Brand"
    elif metric == "sentiment_score":
        ts = df.groupby(["week_start", "brand_name"])["sentiment_score"].mean().reset_index(name="value")
        title = "Weekly Avg Sentiment Score by Brand"
    else:
        ts = df.groupby(["week_start", "brand_name"])["engagement_rate"].mean().reset_index(name="value")
        title = "Weekly Avg Engagement Rate by Brand"

    st.plotly_chart(line_time_series(ts, "week_start", "value", "brand_name", title), use_container_width=True)

with tab_pie:
    brand_sel = st.selectbox("Select Brand", sorted(df["brand_name"].replace("", None).dropna().unique()))
    df_brand = df[df["brand_name"] == brand_sel]
    platform_dist = df_brand.groupby("platform").size().reset_index(name="count")
    st.plotly_chart(pie_chart(platform_dist, "platform", "count", f"{brand_sel} — Platform Distribution"), use_container_width=True)

with tab_kw:
    brand_kw = st.selectbox("Brand for keywords", sorted(df["brand_name"].replace("", None).dropna().unique()), key="kw_brand")
    method = st.selectbox("Keyword method", ["tfidf", "textrank", "keybert"])
    top_n = st.slider("Top N keywords", 5, 50, 20)

    df_brand_kw = df[df["brand_name"] == brand_kw]
    combined_text = " ".join(df_brand_kw["text_content"].dropna().sample(min(200, len(df_brand_kw))).tolist())

    if st.button("Generate Keyword Cloud"):
        with st.spinner("Calling Keyword API..."):
            result = extract_keywords(combined_text, top_n=top_n, methods=[method])
        if "error" in result and not result.get(method):
            st.error(f"Keyword API error: {result['error']}")
        else:
            raw = result.get(method, [])
            if isinstance(raw[0], list) if raw else False:
                freq = {item[0]: item[1] for item in raw}
            elif isinstance(raw[0], dict) if raw else False:
                freq = {item.get("keyword", item.get("word", "")): item.get("score", 1) for item in raw}
            else:
                freq = {str(item): 1 for item in raw}
            if freq:
                st.plotly_chart(wordcloud_figure(freq, f"{brand_kw} — {method.upper()} Keywords"), use_container_width=True)
                with st.expander("Raw keyword scores"):
                    st.json(freq)
            else:
                st.info("No keywords returned.")
