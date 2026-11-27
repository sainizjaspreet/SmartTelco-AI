"""Prediction helpers for the provisioning risk model."""

from __future__ import annotations

import math
from numbers import Real
from pathlib import Path
from typing import Mapping

import joblib
from sklearn.ensemble import RandomForestClassifier

from ml.train import FEATURE_NAMES, MODEL_PATH, train_and_save_model

_MODEL_CACHE: dict[tuple[str, int], RandomForestClassifier] = {}


def _load_model(model_path: Path) -> RandomForestClassifier:
    """Load a saved model, training it once if the artifact is missing."""
    resolved_path = model_path.resolve()
    if not resolved_path.exists():
        train_and_save_model(resolved_path)

    cache_key = (str(resolved_path), resolved_path.stat().st_mtime_ns)
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    model = joblib.load(resolved_path)
    if not isinstance(model, RandomForestClassifier):
        raise TypeError(f"Model at {resolved_path} is not a RandomForestClassifier.")

    _MODEL_CACHE.clear()
    _MODEL_CACHE[cache_key] = model
    return model


def _validated_feature_values(order_features: Mapping[str, object]) -> list[float]:
    missing_features = [name for name in FEATURE_NAMES if name not in order_features]
    if missing_features:
        raise ValueError(f"Missing required features: {', '.join(missing_features)}.")

    values: list[float] = []
    for name in FEATURE_NAMES:
        value = order_features[name]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{name} must be a number.")
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError(f"{name} must be a finite number.")
        values.append(numeric_value)

    network_capacity, bandwidth, api_latency, complexity = values
    if network_capacity <= 0:
        raise ValueError("network_capacity_mbps must be greater than zero.")
    if bandwidth <= 0:
        raise ValueError("bandwidth_mbps must be greater than zero.")
    if api_latency < 0:
        raise ValueError("api_latency_ms cannot be negative.")
    if not complexity.is_integer() or not 1 <= complexity <= 10:
        raise ValueError("order_complexity must be a whole number from 1 to 10.")
    return values


def predict_failure_risk(
    order_features: Mapping[str, object],
    model_path: Path = MODEL_PATH,
) -> dict[str, object]:
    """Predict failure probability, risk level, and input-based risk factors."""
    values = _validated_feature_values(order_features)
    model = _load_model(model_path)
    probability = float(model.predict_proba([values])[0][1])

    if probability < 0.30:
        risk_level = "Low"
    elif probability < 0.65:
        risk_level = "Medium"
    else:
        risk_level = "High"

    network_capacity, bandwidth, api_latency, complexity = values
    utilization = bandwidth / network_capacity
    contributing_factors = []
    if utilization >= 0.75:
        contributing_factors.append(
            f"Bandwidth demand is {utilization:.0%} of simulated network capacity."
        )
    if api_latency >= 250:
        contributing_factors.append(
            f"API latency is elevated at {api_latency:.0f} ms."
        )
    if complexity >= 7:
        contributing_factors.append(
            f"Order complexity is high ({complexity:.0f} out of 10)."
        )

    return {
        "failure_probability": round(probability, 4),
        "risk_level": risk_level,
        "contributing_factors": contributing_factors,
    }
