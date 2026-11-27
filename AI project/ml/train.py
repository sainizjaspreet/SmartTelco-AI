"""Generate synthetic orders and train the provisioning risk classifier."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

FEATURE_NAMES = (
    "network_capacity_mbps",
    "bandwidth_mbps",
    "api_latency_ms",
    "order_complexity",
)
MODEL_PATH = Path(__file__).resolve().with_name("provisioning_risk_model.joblib")


def generate_synthetic_dataset(
    n_samples: int = 5000,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create made-up order features and failure labels with realistic patterns."""
    if n_samples < 50:
        raise ValueError("n_samples must be at least 50.")

    rng = np.random.default_rng(random_state)
    network_capacity = rng.choice(
        [100, 250, 500, 1000, 2000],
        size=n_samples,
        p=[0.1, 0.2, 0.3, 0.25, 0.15],
    )
    bandwidth = rng.choice(
        [50, 100, 200, 500, 1000],
        size=n_samples,
        p=[0.2, 0.25, 0.25, 0.2, 0.1],
    )
    api_latency = np.clip(
        rng.lognormal(mean=4.5, sigma=0.65, size=n_samples), 20, 1200
    ).round().astype(int)
    order_complexity = rng.integers(1, 11, size=n_samples)

    utilization = bandwidth / network_capacity
    log_odds = (
        -4.5
        + 2.1 * np.maximum(utilization - 0.6, 0)
        + 0.0055 * np.maximum(api_latency - 120, 0)
        + 0.33 * np.maximum(order_complexity - 4, 0)
        + 2.4 * np.maximum(utilization - 1.0, 0)
    )
    failure_probability = 1 / (1 + np.exp(-log_odds))
    failures = rng.binomial(1, failure_probability)

    features = np.column_stack(
        (network_capacity, bandwidth, api_latency, order_complexity)
    )
    return features, failures


def train_and_save_model(
    model_path: Path = MODEL_PATH,
    n_samples: int = 5000,
    random_state: int = 42,
) -> dict[str, float]:
    """Train a random forest, save it, and return holdout evaluation metrics."""
    features, labels = generate_synthetic_dataset(n_samples, random_state)
    train_features, test_features, train_labels, test_labels = train_test_split(
        features,
        labels,
        test_size=0.25,
        random_state=random_state,
        stratify=labels,
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=3,
        random_state=random_state,
    )
    model.fit(train_features, train_labels)

    predicted_labels = model.predict(test_features)
    failure_probabilities = model.predict_proba(test_features)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(test_labels, predicted_labels)),
        "precision": float(
            precision_score(test_labels, predicted_labels, zero_division=0)
        ),
        "recall": float(recall_score(test_labels, predicted_labels, zero_division=0)),
        "f1": float(f1_score(test_labels, predicted_labels, zero_division=0)),
        "roc_auc": float(roc_auc_score(test_labels, failure_probabilities)),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return metrics


def main() -> None:
    """Train the model and print its holdout metrics."""
    metrics = train_and_save_model()
    print(f"Saved model to: {MODEL_PATH}")
    print("Holdout metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.3f}")


if __name__ == "__main__":
    main()
