from fastapi.testclient import TestClient

import agents.workflow as workflow
import backend.main as api
from backend.main import app


def test_health_check(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test.db"))
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_list_process_and_get_order(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(
        workflow,
        "predict_failure_risk",
        lambda _: {
            "failure_probability": 0.1,
            "risk_level": "Low",
            "contributing_factors": [],
        },
    )
    payload = {
        "customer_name": "Avery Customer",
        "email": "avery@example.com",
        "location": "Springfield",
        "product": "Fiber 500 Mbps",
        "bandwidth": 500,
    }

    with TestClient(app) as client:
        created = client.post("/orders", json=payload)
        assert created.status_code == 201
        order = created.json()
        assert order["status"] == "pending"
        assert order["risk_score"] is None
        assert order["predicted_activation_hours"] is None

        listed = client.get("/orders")
        assert listed.status_code == 200
        assert len(listed.json()) == 1

        processed = client.post(f"/orders/{order['order_id']}/process")
        assert processed.status_code == 200
        assert processed.json()["status"] == "completed"
        assert len(processed.json()["execution_history"]) == 6
        assert processed.json()["service_activated"] is True
        assert processed.json()["billing_subscription_id"] is not None
        assert processed.json()["predicted_activation_hours"] == 2

        fetched = client.get(f"/orders/{order['order_id']}")
        assert fetched.status_code == 200
        assert fetched.json()["status"] == "completed"
        assert fetched.json()["risk_score"] == 0.1


def test_high_risk_order_requires_explicit_approval(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(
        workflow,
        "predict_failure_risk",
        lambda _: {
            "failure_probability": 0.9,
            "risk_level": "High",
            "contributing_factors": ["High simulated network utilization."],
        },
    )
    payload = {
        "customer_name": "Avery Customer",
        "email": "avery@example.com",
        "location": "Springfield",
        "product": "Fiber 500 Mbps",
        "bandwidth": 500,
    }

    with TestClient(app) as client:
        created = client.post("/orders", json=payload).json()
        processed = client.post(f"/orders/{created['order_id']}/process")
        approval = client.post(f"/orders/{created['order_id']}/approve")
        fetched = client.get(f"/orders/{created['order_id']}")

    assert processed.status_code == 200
    assert processed.json()["status"] == "manual_review"
    assert processed.json()["approval_required"] is True
    assert processed.json()["approved"] is False
    assert processed.json()["service_activated"] is False
    assert processed.json()["predicted_activation_hours"] == 24
    assert approval.status_code == 200
    assert approval.json()["status"] == "completed"
    assert approval.json()["approved"] is True
    assert approval.json()["predicted_activation_hours"] == 24
    assert fetched.json()["status"] == "completed"
    assert fetched.json()["risk_score"] == 0.9
    assert fetched.json()["service_activated"] is True


def test_billing_failure_can_be_safely_retried_without_reprovisioning(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(
        workflow,
        "predict_failure_risk",
        lambda _: {
            "failure_probability": 0.1,
            "risk_level": "Low",
            "contributing_factors": [],
        },
    )
    payload = {
        "customer_name": "Avery Customer",
        "email": "avery@example.com",
        "location": "Billing Outage Zone",
        "product": "Fiber 500 Mbps",
        "bandwidth": 500,
    }

    with TestClient(app) as client:
        created = client.post("/orders", json=payload).json()
        processed = client.post(f"/orders/{created['order_id']}/process")
        retried = client.post(
            f"/orders/{created['order_id']}/billing/retry"
        )

    assert processed.status_code == 200
    assert processed.json()["status"] == "manual_review"
    assert processed.json()["service_activated"] is False
    assert retried.status_code == 200
    assert retried.json()["status"] == "manual_review"
    assert retried.json()["service_activated"] is False
    provisioning_events = [
        event
        for event in retried.json()["execution_history"]
        if event["agent"] == "Fulfillment Agent"
        and event["status"] == "provisioned"
    ]
    assert len(provisioning_events) == 1


def test_billing_retry_endpoint_can_complete_a_recovered_order(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(
        workflow,
        "predict_failure_risk",
        lambda _: {
            "failure_probability": 0.1,
            "risk_level": "Low",
            "contributing_factors": [],
        },
    )
    billing_calls = 0

    def billing_recovers_on_retry(order, _attempt):
        nonlocal billing_calls
        billing_calls += 1
        if billing_calls <= 3:
            return {
                "success": False,
                "temporary": True,
                "message": "Simulated temporary billing failure.",
            }
        return {
            "success": True,
            "temporary": False,
            "subscription_id": f"subscription-{order['order_id']}",
            "message": "Simulated billing subscription was created.",
        }

    monkeypatch.setattr(
        workflow,
        "create_billing_subscription",
        billing_recovers_on_retry,
    )
    payload = {
        "customer_name": "Avery Customer",
        "email": "avery@example.com",
        "location": "Springfield",
        "product": "Fiber 500 Mbps",
        "bandwidth": 500,
    }

    with TestClient(app) as client:
        created = client.post("/orders", json=payload).json()
        processed = client.post(f"/orders/{created['order_id']}/process")
        retried = client.post(
            f"/orders/{created['order_id']}/billing/retry"
        )

    assert processed.status_code == 200
    assert processed.json()["status"] == "manual_review"
    assert processed.json()["service_activated"] is False
    assert retried.status_code == 200
    assert retried.json()["status"] == "completed"
    assert retried.json()["service_activated"] is True
    assert retried.json()["billing_subscription_id"] is not None
    provisioning_events = [
        event
        for event in retried.json()["execution_history"]
        if event["agent"] == "Fulfillment Agent"
        and event["status"] == "provisioned"
    ]
    assert len(provisioning_events) == 1


def test_create_order_rejects_unknown_product(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test.db"))
    payload = {
        "customer_name": "Avery Customer",
        "email": "avery@example.com",
        "location": "Springfield",
        "product": "Unlisted product",
        "bandwidth": 500,
    }

    with TestClient(app) as client:
        response = client.post("/orders", json=payload)

    assert response.status_code == 422


def test_create_order_rejects_invalid_email_and_bandwidth(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test.db"))
    payload = {
        "customer_name": "Avery Customer",
        "email": "avery@example.com",
        "location": "Springfield",
        "product": "Fiber 500 Mbps",
        "bandwidth": 500,
    }

    with TestClient(app) as client:
        invalid_email = client.post(
            "/orders",
            json={**payload, "email": "not-an-email"},
        )
        mismatched_bandwidth = client.post(
            "/orders",
            json={**payload, "bandwidth": 100},
        )

    assert invalid_email.status_code == 422
    assert mismatched_bandwidth.status_code == 422


def test_missing_order_returns_404(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test.db"))
    with TestClient(app) as client:
        response = client.get("/orders/missing")

    assert response.status_code == 404


def test_insights_api_keeps_request_key_out_of_order_storage(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("DATABASE_PATH", str(tmp_path / "test.db"))
    secret = "demo-session-only-key"

    def fake_insights(order, settings):
        assert settings.api_key.get_secret_value() == secret
        return {
            "issue_explanation": "Review is required.",
            "customer_summary": "Your order needs review.",
            "used_llm": False,
            "notice": "Test fallback.",
        }

    monkeypatch.setattr(api, "generate_order_insights", fake_insights)
    payload = {
        "customer_name": "Avery Customer",
        "email": "avery@example.com",
        "location": "Springfield",
        "product": "Fiber 500 Mbps",
        "bandwidth": 500,
    }

    with TestClient(app) as client:
        order = client.post("/orders", json=payload).json()
        insights = client.post(
            f"/orders/{order['order_id']}/insights",
            json={
                "provider": "openai",
                "model_name": "demo-model",
                "api_key": secret,
            },
        )
        orders = client.get("/orders")

    assert insights.status_code == 200
    assert secret not in insights.text
    assert secret not in orders.text
