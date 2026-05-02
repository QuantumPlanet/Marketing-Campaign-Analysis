"""Cached data-loading helpers shared by all Streamlit pages.

Streamlit re-runs the whole script on every interaction, so we use
@st.cache_data to avoid reloading large parquets on every click.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.paths import (
    SOCIAL_POSTS_ENRICHED_PARQUET,
    SOCIAL_POSTS_PARQUET,
    TREND_COMBINATIONS_CSV,
    TREND_SUMMARY_JSON,
)


@st.cache_data(show_spinner=False)
def load_posts(enriched: bool = False) -> pd.DataFrame:
    path = SOCIAL_POSTS_ENRICHED_PARQUET if enriched else SOCIAL_POSTS_PARQUET
    if enriched and not path.exists():
        path = SOCIAL_POSTS_PARQUET
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_trend_combinations() -> pd.DataFrame:
    return pd.read_csv(TREND_COMBINATIONS_CSV)


@st.cache_data(show_spinner=False)
def load_trend_summary() -> dict:
    import json
    return json.loads(TREND_SUMMARY_JSON.read_text(encoding="utf-8"))


def apply_global_filters(
    df: pd.DataFrame,
    brands: list[str] | None,
    platforms: list[str] | None,
    campaigns: list[str] | None,
    date_range: tuple | None,
) -> pd.DataFrame:
    if brands:
        df = df[df["brand_name"].isin(brands)]
    if platforms:
        df = df[df["platform"].isin(platforms)]
    if campaigns:
        df = df[df["campaign_name"].isin(campaigns)]
    if date_range and len(date_range) == 2:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
        df = df[(df["timestamp"] >= start) & (df["timestamp"] <= end)]
    return df
