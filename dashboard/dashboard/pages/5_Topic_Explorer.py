"""Page 5: Topic Explorer (Liu Yujia's 6-category model).

Shows topic distribution from the parquet (topic_category column), filterable by
brand/campaign. Also allows ad-hoc topic classification of new text via Liu Yujia's API.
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

from dashboard.dashboard.components.api_clients import classify_topic
from dashboard.dashboard.components.charts import bar_chart, pie_chart
from dashboard.dashboard.components.data_loader import (
    apply_global_filters,
    load_posts,
)

st.set_page_config(page_title="Topic Explorer", layout="wide")
st.title("Topic Explorer")
st.caption("Powered by Liu Yujia's Topic Classification model (6 categories)")

df_all = load_posts()

with st.sidebar:
    st.header("Filters")
    all_brands = sorted(df_all["brand_name"].replace("", None).dropna().unique())
    all_campaigns = sorted(df_all["campaign_name"].replace("", None).dropna().unique())
    brands = st.multiselect("Brand", all_brands)
    campaigns = st.multiselect("Campaign", all_campaigns)
    min_date, max_date = df_all["timestamp"].min().date(), df_all["timestamp"].max().date()
    date_range = st.date_input("Date range", value=(min_date, max_date))

df = apply_global_filters(
    df_all, brands or None, None, campaigns or None,
    date_range if len(date_range) == 2 else None,
)

tab_dist, tab_cross, tab_live = st.tabs(["Distribution", "Cross-Analysis", "Live Classify"])

with tab_dist:
    col_l, col_r = st.columns(2)
    with col_l:
        topic_dist = (
            df["topic_category"].replace("", None).dropna()
            .value_counts().reset_index()
        )
        topic_dist.columns = ["topic", "count"]
        st.plotly_chart(
            bar_chart(topic_dist, "count", "topic", orientation="h", title="Topic Distribution"),
            use_container_width=True,
        )
    with col_r:
        st.plotly_chart(
            pie_chart(topic_dist, "topic", "count", title="Topic Share"),
            use_container_width=True,
        )

with tab_cross:
    groupby_dim = st.selectbox("Group by", ["brand_name", "campaign_name", "platform"])
    top_dims = df[groupby_dim].replace("", None).dropna().value_counts().head(10).index.tolist()
    df_top = df[df[groupby_dim].isin(top_dims)]
    cross = (
        df_top.groupby([groupby_dim, "topic_category"])
        .size()
        .reset_index(name="count")
    )
    from dashboard.dashboard.components.charts import stacked_bar
    st.plotly_chart(
        stacked_bar(cross, groupby_dim, "count", "topic_category",
                    f"Topic Distribution by {groupby_dim}"),
        use_container_width=True,
    )

with tab_live:
    st.subheader("Classify new text via Liu Yujia's API")
    text_input = st.text_area("Paste text here", height=120, placeholder="Enter a social media post…")
    if st.button("Classify Topic"):
        if not text_input.strip():
            st.warning("Please enter some text.")
        else:
            with st.spinner("Calling Topic API…"):
                result = classify_topic(text_input.strip())
            if "error" in result:
                st.error(f"Topic API error: {result['error']}")
            else:
                st.success(f"**Predicted Topic:** {result.get('label', 'unknown')}")
                conf = result.get("confidence", 0)
                st.metric("Confidence", f"{conf:.2%}" if conf else "n/a")
                top3 = result.get("top3", [])
                if top3:
                    with st.expander("Top 3 candidates"):
                        st.json(top3)
