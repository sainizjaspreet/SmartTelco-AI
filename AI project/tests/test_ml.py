from pathlib import Path

import numpy as np
import pytest

from ml.predict import predict_failure_risk
from ml.train import generate_synthetic_dataset, train_and_save_model

SAMPLE_FEATURES = {
    "network_capacity_mbps": 500,
    "bandwidth_mbps": 1000,
    "api_latency_ms": 400,
    "order_complexity": 9,
}


def test_synthetic_dataset_is_reproducible() -> None:
    first_features, first_labels = generate_synthetic_dataset(
        n_samples=200, random_state=7
    )
    second_features, second_labels = generate_synthetic_dataset(
        n_samples=200, random_state=7
    )

    assert np.array_equal(first_features, second_features)
    assert np.array_equal(first_labels, second_labels)
    assert set(first_labels) == {0, 1}


def test_training_saves_model_and_returns_evaluation_metrics(tmp_path: Path) -> None:
    model_path = tmp_path / "risk-model.joblib"

    metrics = train_and_save_model(model_path, n_samples=1000)

    assert model_path.exists()
    assert set(metrics) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert all(0 <= value <= 1 for value in metrics.values())


def test_prediction_trains_missing_model_and_returns_risk_details(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "missing-model.joblib"

    prediction = predict_failure_risk(SAMPLE_FEATURES, model_path=model_path)
    low_risk_prediction = predict_failure_risk(
        {
            "network_capacity_mbps": 2000,
            "bandwidth_mbps": 50,
            "api_latency_ms": 40,
            "order_complexity": 1,
        },
        model_path=model_path,
    )

    assert model_path.exists()
    assert 0 <= prediction["failure_probability"] <= 1
    assert prediction["risk_level"] in {"Low", "Medium", "High"}
    assert prediction["contributing_factors"]
    assert (
        prediction["failure_probability"]
        > low_risk_prediction["failure_probability"]
    )


def test_prediction_rejects_invalid_features(tmp_path: Path) -> None:
    invalid_features = {
        **SAMPLE_FEATURES,
        "network_capacity_mbps": 0,
    }

    with pytest.raises(ValueError, match="network_capacity_mbps"):
        predict_failure_risk(invalid_features, model_path=tmp_path / "model.joblib")
