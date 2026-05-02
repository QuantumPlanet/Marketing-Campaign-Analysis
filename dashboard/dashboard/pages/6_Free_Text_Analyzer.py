"""Page 6: Free Text Analyzer.

User pastes arbitrary text. We call all 4 APIs in parallel (using Python threads)
and render a comprehensive multi-pane analysis result.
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

import concurrent.futures
from typing import Any

import streamlit as st

from dashboard.dashboard.components.api_clients import (
    absa_predict,
    classify_topic,
    extract_keywords,
    predict_sentiment,
)
from dashboard.dashboard.components.charts import bar_chart, wordcloud_figure

st.set_page_config(page_title="Free Text Analyzer", layout="wide")
st.title("Free Text Analyzer")
st.caption("Paste any text — all 4 AI models will analyse it simultaneously")

text = st.text_area(
    "Input text",
    height=160,
    placeholder="e.g. Just bought the new Samsung Galaxy. Battery is excellent but the camera disappoints. #smartphones",
)

with st.sidebar:
    st.header("ABSA Settings")
    aspect = st.text_input("Aspect for ABSA", value="battery")
    top_n_kw = st.slider("Top N keywords", 5, 30, 10)

if st.button("Analyse", disabled=not text.strip(), type="primary"):
    stripped = text.strip()

    def call_keywords() -> dict[str, Any]:
        return extract_keywords(stripped, top_n=top_n_kw)

    def call_topic() -> dict[str, Any]:
        return classify_topic(stripped)

    def call_sentiment() -> dict[str, Any]:
        return predict_sentiment(stripped)

    def call_absa() -> dict[str, Any]:
        return absa_predict(stripped, aspect)

    with st.spinner("Running 4 models in parallel..."):
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
            fut_kw = executor.submit(call_keywords)
            fut_topic = executor.submit(call_topic)
            fut_sent = executor.submit(call_sentiment)
            fut_absa = executor.submit(call_absa)
            kw_res = fut_kw.result()
            topic_res = fut_topic.result()
            sent_res = fut_sent.result()
            absa_res = fut_absa.result()

    st.success("Analysis complete!")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Topic Classification")
        if "error" in topic_res and not topic_res.get("label"):
            st.warning(f"Topic API offline: {topic_res['error']}")
        else:
            st.metric("Topic", topic_res.get("label", "unknown"))
            conf = topic_res.get("confidence", 0)
            st.metric("Confidence", f"{conf:.2%}" if conf else "n/a")
            top3 = topic_res.get("top3", [])
            if top3:
                st.json(top3)

    with col2:
        st.subheader("Sentiment Analysis")
        if "error" in sent_res and sent_res.get("sentiment_label") == "unknown":
            st.warning(f"Sentiment API offline: {sent_res['error']}")
        else:
            scores_data = {
                "dimension": ["positive", "negative", "neutral", "referral", "community", "discussion"],
                "score": [
                    sent_res.get("positive_score", 0),
                    sent_res.get("negative_score", 0),
                    sent_res.get("neutral_score", 0),
                    sent_res.get("referral_score", 0),
                    sent_res.get("community_score", 0),
                    sent_res.get("discussion_score", 0),
                ],
            }
            import pandas as pd
            scores_df = pd.DataFrame(scores_data)
            st.plotly_chart(
                bar_chart(scores_df, "score", "dimension", orientation="h",
                          title="6-Dimension Sentiment Scores"),
                use_container_width=True,
            )

    st.divider()
    col3, col4 = st.columns(2)

    with col3:
        st.subheader(f"ABSA — aspect: \"{aspect}\"")
        if "error" in absa_res and absa_res.get("sentiment") == "unknown":
            st.warning(f"ABSA API offline: {absa_res['error']}")
        else:
            st.metric("Aspect Sentiment", absa_res.get("sentiment", "N/A"))
            c1, c2, c3 = st.columns(3)
            c1.metric("Prob Positive", f"{absa_res.get('prob_positive', 0):.2%}")
            c2.metric("Prob Neutral", f"{absa_res.get('prob_neutral', 0):.2%}")
            c3.metric("Prob Negative", f"{absa_res.get('prob_negative', 0):.2%}")

    with col4:
        st.subheader("Keywords")
        if "error" in kw_res:
            st.warning(f"Keyword API offline: {kw_res['error']}")
        else:
            method_tabs = st.tabs(["TF-IDF", "TextRank", "KeyBERT"])
            for tab, method in zip(method_tabs, ["tfidf", "textrank", "keybert"]):
                with tab:
                    raw = kw_res.get(method, [])
                    if raw:
                        if isinstance(raw[0], (list, tuple)):
                            freq = {item[0]: item[1] for item in raw}
                        elif isinstance(raw[0], dict):
                            freq = {item.get("keyword", item.get("word", "")): item.get("score", 1) for item in raw}
                        else:
                            freq = {str(item): 1 for item in raw}
                        st.plotly_chart(wordcloud_figure(freq, f"{method.upper()}"), use_container_width=True)
                    else:
                        st.info("No keywords from this method.")
