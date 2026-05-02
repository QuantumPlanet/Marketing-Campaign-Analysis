import re
from typing import Iterable

import pandas as pd

from .constants import TEXT_FIELDS

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    text = text.lower().replace("#", " ").replace("@", " ")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def combine_text_fields(frame: pd.DataFrame, fields: Iterable[str] = TEXT_FIELDS) -> pd.Series:
    combined = []
    for _, row in frame.loc[:, list(fields)].fillna("").iterrows():
        parts = [normalize_text(row[field]) for field in fields if normalize_text(row[field])]
        combined.append(" ".join(parts).strip())
    return pd.Series(combined, index=frame.index, name="combined_text")


def normalize_text_for_transformer(value: object) -> str:
    """Preprocessing aligned with cardiffnlp/twitter-roberta-base-sentiment.

    Preserves casing, normalizes user mentions to ``@user`` and URLs to ``http``
    so the tokens match the model's pre-training distribution.
    """

    if pd.isna(value):
        return ""
    text = str(value)
    tokens: list[str] = []
    for token in text.split():
        if len(token) > 1 and token.startswith("@"):
            tokens.append("@user")
        elif token.startswith("http"):
            tokens.append("http")
        else:
            tokens.append(token)
    cleaned = " ".join(tokens)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def combine_text_fields_for_transformer(
    frame: pd.DataFrame, fields: Iterable[str] = TEXT_FIELDS
) -> pd.Series:
    """Variant of :func:`combine_text_fields` that keeps casing and social tokens."""

    combined = []
    for _, row in frame.loc[:, list(fields)].fillna("").iterrows():
        parts = [
            normalize_text_for_transformer(row[field])
            for field in fields
            if normalize_text_for_transformer(row[field])
        ]
        combined.append(" ".join(parts).strip())
    return pd.Series(combined, index=frame.index, name="combined_text")


def count_mentions(value: object) -> int:
    if pd.isna(value):
        return 0
    text = str(value).strip()
    if not text:
        return 0
    explicit = re.findall(r"@\w+", text)
    if explicit:
        return len(explicit)
    return len([part for part in text.split(",") if part.strip()])
