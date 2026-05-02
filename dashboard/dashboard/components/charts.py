"""Reusable Plotly chart builders.

Every chart function returns a plotly `Figure` object; the caller
uses `st.plotly_chart(fig, use_container_width=True)`.

All charts follow a consistent dark-navy colour scheme with a transparent background
so they blend naturally into Streamlit's dark or light themes.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

BRAND_PALETTE: list[str] = px.colors.qualitative.Plotly
SENTIMENT_COLORS: dict[str, str] = {
    "Positive": "#2ECC71",
    "Neutral": "#F39C12",
    "Negative": "#E74C3C",
    "positive": "#2ECC71",
    "neutral": "#F39C12",
    "negative": "#E74C3C",
    "unknown": "#95A5A6",
}

_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=20, r=20, t=40, b=20),
    font=dict(family="Inter, sans-serif", size=12),
)


def _apply_layout(fig: go.Figure, title: str = "") -> go.Figure:
    fig.update_layout(title=title, **_LAYOUT)
    return fig


def line_time_series(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    title: str = "",
) -> go.Figure:
    fig = px.line(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        color_discrete_sequence=BRAND_PALETTE,
    )
    fig.update_traces(mode="lines+markers", marker=dict(size=4))
    return _apply_layout(fig, title)


def bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    orientation: str = "v",
    title: str = "",
) -> go.Figure:
    fig = px.bar(
        df,
        x=x_col if orientation == "v" else y_col,
        y=y_col if orientation == "v" else x_col,
        color=color_col,
        orientation=orientation,
        color_discrete_sequence=BRAND_PALETTE,
        barmode="group",
    )
    return _apply_layout(fig, title)


def stacked_bar(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str,
    title: str = "",
) -> go.Figure:
    fig = px.bar(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        barmode="stack",
        color_discrete_sequence=BRAND_PALETTE,
    )
    return _apply_layout(fig, title)


def pie_chart(
    df: pd.DataFrame,
    names_col: str,
    values_col: str,
    title: str = "",
) -> go.Figure:
    fig = px.pie(df, names=names_col, values=values_col, color_discrete_sequence=BRAND_PALETTE)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return _apply_layout(fig, title)


def heatmap(
    matrix: pd.DataFrame,
    title: str = "",
    colorscale: str = "RdYlGn",
    zmin: Optional[float] = None,
    zmax: Optional[float] = None,
) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=matrix.values,
            x=list(matrix.columns),
            y=list(matrix.index),
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            text=matrix.values.round(3),
            texttemplate="%{text}",
        )
    )
    return _apply_layout(fig, title)


def scatter_bubble(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    size_col: str,
    color_col: str,
    hover_name: Optional[str] = None,
    title: str = "",
) -> go.Figure:
    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        size=size_col,
        color=color_col,
        hover_name=hover_name,
        color_discrete_sequence=BRAND_PALETTE,
        size_max=40,
    )
    return _apply_layout(fig, title)


def sentiment_gauge(positive: float, negative: float, neutral: float, title: str = "Sentiment") -> go.Figure:
    total = positive + negative + neutral or 1.0
    pos_pct = positive / total * 100

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(pos_pct, 1),
            title={"text": title},
            number={"suffix": "% Positive"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": SENTIMENT_COLORS["Positive"]},
                "steps": [
                    {"range": [0, 33], "color": "#2C2C2C"},
                    {"range": [33, 66], "color": "#3C3C3C"},
                    {"range": [66, 100], "color": "#4C4C4C"},
                ],
                "threshold": {
                    "line": {"color": "white", "width": 4},
                    "thickness": 0.75,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(**_LAYOUT)
    return fig


def wordcloud_figure(freq_dict: dict[str, float | int], title: str = "Keywords") -> go.Figure:
    """Build a Plotly figure wrapping a wordcloud image."""

    import io

    from PIL import Image
    from wordcloud import WordCloud

    if not freq_dict:
        fig = go.Figure()
        fig.add_annotation(text="No keywords available", showarrow=False, font=dict(size=16))
        return _apply_layout(fig, title)

    wc = WordCloud(
        width=800,
        height=400,
        background_color="white",
        max_words=80,
        colormap="viridis",
    ).generate_from_frequencies(freq_dict)

    buf = io.BytesIO()
    wc.to_image().save(buf, format="PNG")
    buf.seek(0)
    img = Image.open(buf)

    fig = px.imshow(img)
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)
    return _apply_layout(fig, title)
