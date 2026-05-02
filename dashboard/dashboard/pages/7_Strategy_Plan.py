"""Page 7: Strategy Plan generator and downloader."""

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

st.set_page_config(page_title="Strategy Plan", layout="wide")
st.title("Marketing Campaign Strategy Plan")
st.caption("Rule-based report generated from Wang Yining's trend combinations + post analytics")

with st.sidebar:
    top_n = st.slider("Top N combinations per section", 3, 20, 5)
    st.info("Click 'Generate' to build a fresh report. Takes ~2s (reads local CSV/parquet, no API calls).")

if st.button("Generate Strategy Plan", type="primary"):
    with st.spinner("Building strategy report…"):
        try:
            from dashboard.strategy.rules_engine import generate_strategy_plan
            report = generate_strategy_plan(top_n=top_n)
            st.session_state["strategy_report"] = report
        except Exception as exc:
            st.error(f"Failed to generate report: {exc}")
            st.stop()

if "strategy_report" in st.session_state:
    report = st.session_state["strategy_report"]
    st.markdown(report, unsafe_allow_html=False)
    st.divider()
    col1, col2 = st.columns(2)
    col1.download_button(
        "Download as Markdown",
        report,
        file_name="marketing_strategy_plan.md",
        mime="text/markdown",
    )
    col2.download_button(
        "Download as TXT",
        report,
        file_name="marketing_strategy_plan.txt",
        mime="text/plain",
    )
else:
    st.info("Click **Generate Strategy Plan** to create the report.")
