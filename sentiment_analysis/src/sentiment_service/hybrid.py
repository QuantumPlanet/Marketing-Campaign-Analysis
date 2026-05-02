from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .constants import (
    NEGATIVE_TERMS,
    NEUTRAL_PATTERNS,
    NEUTRAL_TERMS,
    POSITIVE_TERMS,
    STRONG_NEGATIVE_PATTERNS,
    STRONG_POSITIVE_PATTERNS,
    TRAINING_LABELS,
)


def _softmax(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    shifted = array - np.max(array)
    exp_values = np.exp(shifted)
    return exp_values / exp_values.sum()


def _term_count(text: str, terms: tuple[str, ...]) -> int:
    return sum(bool(re.search(rf"\b{re.escape(term)}\b", text)) for term in terms)


def lexicon_signal_from_text(
    text: str,
    positive_patterns: tuple[tuple[str, float], ...] = STRONG_POSITIVE_PATTERNS,
    negative_patterns: tuple[tuple[str, float], ...] = STRONG_NEGATIVE_PATTERNS,
    neutral_patterns: tuple[tuple[str, float], ...] = NEUTRAL_PATTERNS,
    positive_terms: tuple[str, ...] = POSITIVE_TERMS,
    negative_terms: tuple[str, ...] = NEGATIVE_TERMS,
    neutral_terms: tuple[str, ...] = NEUTRAL_TERMS,
) -> tuple[str | None, float, dict[str, float]]:
    lowered = text.lower()
    positive_strength = sum(weight for phrase, weight in positive_patterns if phrase in lowered)
    negative_strength = sum(weight for phrase, weight in negative_patterns if phrase in lowered)
    neutral_strength = sum(weight for phrase, weight in neutral_patterns if phrase in lowered)

    positive_strength += 0.45 * _term_count(lowered, positive_terms)
    negative_strength += 0.45 * _term_count(lowered, negative_terms)
    neutral_strength += 0.35 * _term_count(lowered, neutral_terms)

    if "not good" in lowered or "not great" in lowered:
        negative_strength += 1.8
        positive_strength *= 0.6
    if "not bad" in lowered:
        positive_strength += 1.4
        negative_strength *= 0.6

    scores = {
        "Positive": positive_strength,
        "Negative": negative_strength,
        "Neutral": neutral_strength,
    }
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    if ordered[0][1] < 1.0:
        return None, ordered[0][1], scores
    if ordered[0][1] - ordered[1][1] < 0.75:
        return None, ordered[0][1], scores
    return ordered[0][0], ordered[0][1], scores


@dataclass
class HybridSentimentClassifier:
    base_estimator: Any
    positive_patterns: tuple[tuple[str, float], ...] = STRONG_POSITIVE_PATTERNS
    negative_patterns: tuple[tuple[str, float], ...] = STRONG_NEGATIVE_PATTERNS
    neutral_patterns: tuple[tuple[str, float], ...] = NEUTRAL_PATTERNS
    positive_terms: tuple[str, ...] = POSITIVE_TERMS
    negative_terms: tuple[str, ...] = NEGATIVE_TERMS
    neutral_terms: tuple[str, ...] = NEUTRAL_TERMS

    def fit(self, X: pd.Series, y: pd.Series, **fit_params: Any) -> "HybridSentimentClassifier":
        self.base_estimator.fit(X, y, **fit_params)
        self.classes_ = self.base_estimator.classes_
        return self

    def predict_proba(self, X: list[str] | pd.Series) -> np.ndarray:
        base_probabilities = self.base_estimator.predict_proba(X)
        adjusted = []
        for text, base_probs in zip(X, base_probabilities):
            adjusted.append(self._adjust_probabilities(str(text), np.asarray(base_probs, dtype=float)))
        return np.vstack(adjusted)

    def predict(self, X: list[str] | pd.Series) -> np.ndarray:
        probabilities = self.predict_proba(X)
        return np.asarray([self.classes_[idx] for idx in probabilities.argmax(axis=1)])

    def _lexicon_prior(self, text: str) -> tuple[np.ndarray, float]:
        _, strength, scores = lexicon_signal_from_text(
            text,
            positive_patterns=self.positive_patterns,
            negative_patterns=self.negative_patterns,
            neutral_patterns=self.neutral_patterns,
            positive_terms=self.positive_terms,
            negative_terms=self.negative_terms,
            neutral_terms=self.neutral_terms,
        )
        positive_strength = scores["Positive"]
        negative_strength = scores["Negative"]
        neutral_strength = scores["Neutral"]

        logits = [
            negative_strength - 0.55 * positive_strength,
            0.4 + neutral_strength - 0.18 * abs(positive_strength - negative_strength),
            positive_strength - 0.55 * negative_strength,
        ]
        prior = _softmax(logits)
        strength = max(positive_strength, negative_strength, neutral_strength)
        return prior, strength

    def _adjust_probabilities(self, text: str, base_probs: np.ndarray) -> np.ndarray:
        class_index = {label: idx for idx, label in enumerate(self.classes_)}
        target_order = [class_index[label] for label in TRAINING_LABELS]
        ordered_base = base_probs[target_order]
        prior, strength = self._lexicon_prior(text)
        if strength < 1.0:
            return base_probs

        base_label = TRAINING_LABELS[int(ordered_base.argmax())]
        prior_label = TRAINING_LABELS[int(prior.argmax())]
        contradiction = base_label != prior_label and prior.max() >= 0.68

        blend_weight = 0.18
        if strength >= 2.0:
            blend_weight = 0.35
        if strength >= 3.0:
            blend_weight = 0.55
        if contradiction and strength >= 2.0:
            blend_weight = 0.68
        if contradiction and strength >= 3.5:
            blend_weight = 0.78

        mixed = (1.0 - blend_weight) * ordered_base + blend_weight * prior
        mixed = mixed / mixed.sum()

        reordered = np.asarray(base_probs, dtype=float).copy()
        for idx, label in enumerate(TRAINING_LABELS):
            reordered[class_index[label]] = mixed[idx]
        return reordered
