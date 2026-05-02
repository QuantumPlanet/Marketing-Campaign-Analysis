"""Page 3: Product & Aspect Sentiment (Chan Jinhong ABSA).

Select one or more products, type the aspect of interest, call the ABSA API,
and visualise aspect-level sentiment as a horizontal bar chart.
Also supports side-by-side product comparison across a predefined aspect list.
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

from dashboard.dashboard.components.api_clients import absa_batch, get_absa_aspects
from dashboard.dashboard.components.charts import bar_chart
from dashboard.dashboard.components.data_loader import load_posts

st.set_page_config(page_title="Product Aspect Sentiment", layout="wide")
st.title("Product & Aspect Sentiment")
st.caption("Powered by Chan Jinhong's DistilBERT ABSA model")

df_all = load_posts()
all_products = sorted(df_all["product_name"].replace("", None).dropna().unique())

with st.sidebar:
    st.header("Settings")
    known_aspects = get_absa_aspects()
    aspect_hint = known_aspects[:20] if known_aspects else ["battery", "display", "performance", "price", "design"]
    st.caption(f"Known aspects ({len(known_aspects)} total). Type any below.")
    aspect = st.text_input("Aspect to analyse", value=aspect_hint[0] if aspect_hint else "quality")
    n_samples = st.slider("Sample reviews per product", 5, 50, 10)

tab_single, tab_compare = st.tabs(["Single Product", "Compare Products"])

with tab_single:
    product = st.selectbox("Select Product", all_products)
    if st.button("Analyse aspect", key="btn_single"):
        df_prod = df_all[df_all["product_name"] == product]
        reviews = df_prod["text_content"].dropna().sample(min(n_samples, len(df_prod))).tolist()
        if not reviews:
            st.warning("No reviews found for this product.")
        else:
            records = [{"review": r, "aspect": aspect} for r in reviews]
            with st.spinner(f"Calling ABSA API for {len(records)} reviews..."):
                results = absa_batch(records)

            result_df = pd.DataFrame(results)
            if "error" in result_df.columns and result_df["error"].notna().any():
                st.error(f"Some predictions failed: {result_df['error'].dropna().iloc[0]}")
            else:
                sent_counts = result_df["sentiment"].value_counts().reset_index()
                sent_counts.columns = ["Sentiment", "Count"]
                st.plotly_chart(
                    bar_chart(sent_counts, "Sentiment", "Count", orientation="h",
                              title=f'"{aspect}" sentiment — {product}'),
                    use_container_width=True,
                )
                avg_pos = result_df["prob_positive"].mean()
                avg_neg = result_df["prob_negative"].mean()
                avg_neu = result_df["prob_neutral"].mean()
                c1, c2, c3 = st.columns(3)
                c1.metric("Avg Positive", f"{avg_pos:.2%}")
                c2.metric("Avg Neutral", f"{avg_neu:.2%}")
                c3.metric("Avg Negative", f"{avg_neg:.2%}")
                with st.expander("Detailed results"):
                    st.dataframe(result_df[["review", "sentiment", "prob_positive", "prob_neutral", "prob_negative"]])

with tab_compare:
    products_sel = st.multiselect("Choose products to compare", all_products, default=all_products[:3] if len(all_products) >= 3 else all_products)
    if st.button("Compare", key="btn_compare"):
        if len(products_sel) < 2:
            st.warning("Select at least 2 products.")
        else:
            rows = []
            for prod in products_sel:
                df_p = df_all[df_all["product_name"] == prod]
                sample = df_p["text_content"].dropna().sample(min(n_samples, len(df_p))).tolist()
                if not sample:
                    continue
                records = [{"review": r, "aspect": aspect} for r in sample]
                with st.spinner(f"ABSA for {prod}..."):
                    res = absa_batch(records)
                res_df = pd.DataFrame(res)
                rows.append({
                    "product": prod,
                    "positive": res_df["prob_positive"].mean(),
                    "neutral": res_df["prob_neutral"].mean(),
                    "negative": res_df["prob_negative"].mean(),
                })
            if rows:
                comp_df = pd.DataFrame(rows)
                melted = comp_df.melt(id_vars="product", var_name="sentiment", value_name="score")
                from dashboard.dashboard.components.charts import stacked_bar
                st.plotly_chart(
                    stacked_bar(melted, "product", "score", "sentiment",
                                f'Aspect "{aspect}" — Product Comparison'),
                    use_container_width=True,
                )
