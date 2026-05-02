from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from .constants import (
    COMMUNITY_FIELDS,
    DISCUSSION_FIELDS,
    LOG_SCALED_FIELDS,
    QUESTION_PATTERNS,
    RECOMMENDATION_PATTERNS,
)
from .text_utils import combine_text_fields, count_mentions


def _compile_union(patterns: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{pattern})" for pattern in patterns), flags=re.IGNORECASE)


RECOMMENDATION_RE = _compile_union(RECOMMENDATION_PATTERNS)
QUESTION_RE = _compile_union(QUESTION_PATTERNS)


@dataclass
class AuxiliaryScoreModel:
    community_scaler: MinMaxScaler
    discussion_scaler: MinMaxScaler
    log_scaled_fields: tuple[str, ...] = LOG_SCALED_FIELDS
    community_fields: tuple[str, ...] = COMMUNITY_FIELDS
    discussion_fields: tuple[str, ...] = DISCUSSION_FIELDS

    def _transform_field(self, series: pd.Series, field: str) -> pd.Series:
        numeric = pd.to_numeric(series, errors="coerce").fillna(0.0).clip(lower=0.0 if field != "user_engagement_growth" else None)
        if field in self.log_scaled_fields:
            return np.log1p(numeric)
        return numeric.astype(float)

    def score_frame(self, frame: pd.DataFrame, probabilities: pd.DataFrame) -> pd.DataFrame:
        scored = prepare_score_inputs(frame)
        community_values = np.column_stack([self._transform_field(scored[field], field) for field in self.community_fields])
        discussion_values = np.column_stack([self._transform_field(scored[field], field) for field in self.discussion_fields])

        community_scaled = self.community_scaler.transform(community_values)
        discussion_scaled = self.discussion_scaler.transform(discussion_values)

        community_score = (
            0.35 * community_scaled[:, 0]
            + 0.25 * community_scaled[:, 1]
            + 0.20 * community_scaled[:, 2]
            + 0.10 * community_scaled[:, 3]
            + 0.10 * community_scaled[:, 4]
        )
        discussion_score = (
            0.45 * discussion_scaled[:, 0]
            + 0.30 * discussion_scaled[:, 1]
            + 0.15 * discussion_scaled[:, 3]
            + 0.10 * discussion_scaled[:, 2]
        )
        referral_score = np.clip(
            0.55 * probabilities["Positive"].to_numpy()
            + 0.25 * scored["recommendation_intent_flag"].to_numpy()
            + 0.20 * (1.0 - probabilities["Negative"].to_numpy()),
            0.0,
            1.0,
        )

        return pd.DataFrame(
            {
                "referral_score": np.clip(referral_score, 0.0, 1.0),
                "community_score": np.clip(community_score, 0.0, 1.0),
                "discussion_score": np.clip(discussion_score, 0.0, 1.0),
            },
            index=frame.index,
        )


def prepare_score_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()
    for field in (
        "likes_count",
        "shares_count",
        "comments_count",
        "impressions",
        "engagement_rate",
        "user_engagement_growth",
    ):
        if field not in prepared:
            prepared[field] = 0.0

    if "combined_text" not in prepared:
        prepared["combined_text"] = combine_text_fields(prepared)
    if "mentions_count" not in prepared:
        prepared["mentions_count"] = prepared.get("mentions", pd.Series("", index=prepared.index)).apply(count_mentions)

    prepared["recommendation_intent_flag"] = prepared["combined_text"].str.contains(RECOMMENDATION_RE, na=False).astype(float)
    prepared["question_flag"] = prepared["combined_text"].str.contains(QUESTION_RE, na=False).astype(float)
    return prepared


def fit_auxiliary_score_model(train_frame: pd.DataFrame) -> AuxiliaryScoreModel:
    prepared = prepare_score_inputs(train_frame)
    community_matrix = np.column_stack(
        [
            np.log1p(pd.to_numeric(prepared[field], errors="coerce").fillna(0.0).clip(lower=0.0))
            if field in LOG_SCALED_FIELDS
            else pd.to_numeric(prepared[field], errors="coerce").fillna(0.0)
            for field in COMMUNITY_FIELDS
        ]
    )
    discussion_matrix = np.column_stack(
        [
            np.log1p(pd.to_numeric(prepared[field], errors="coerce").fillna(0.0).clip(lower=0.0))
            if field in LOG_SCALED_FIELDS
            else pd.to_numeric(prepared[field], errors="coerce").fillna(0.0)
            for field in DISCUSSION_FIELDS
        ]
    )

    return AuxiliaryScoreModel(
        community_scaler=MinMaxScaler().fit(community_matrix),
        discussion_scaler=MinMaxScaler().fit(discussion_matrix),
    )


def probabilities_to_api_scores(probability_frame: pd.DataFrame) -> Dict[str, pd.Series]:
    return {
        "positive_score": probability_frame["Positive"],
        "negative_score": probability_frame["Negative"],
        "neutral_score": probability_frame["Neutral"],
    }
