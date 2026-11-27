import agents.workflow as workflow

SAMPLE_ORDER = {
    "order_id": "test-order",
    "customer_name": "Avery Customer",
    "email": "avery@example.com",
    "location": "Springfield",
    "product": "Fiber 500 Mbps",
    "bandwidth": 500,
}


def set_risk_prediction(monkeypatch, level: str, probability: float) -> None:
    monkeypatch.setattr(
        workflow,
        "predict_failure_risk",
        lambda _: {
            "failure_probability": probability,
            "risk_level": level,
            "contributing_factors": [],
        },
    )


def fail_if_called(*args, **kwargs) -> None:
    raise AssertionError("This agent should not run.")


def test_workflow_runs_three_agents_and_completes_order(monkeypatch) -> None:
    set_risk_prediction(monkeypatch, "Low", 0.1)

    result = workflow.run_order_workflow(SAMPLE_ORDER)

    assert result["status"] == "completed"
    assert result["decision"] == "completed"
    assert result["predicted_activation_hours"] == 2
    assert result["service_activated"] is True
    assert result["billing_subscription_id"] == "subscription-test-order"
    assert [event["agent"] for event in result["execution_history"]] == [
        "Order Validation Agent",
        "Service Qualification Agent",
        "Fulfillment Agent",
        "Fulfillment Agent",
        "Billing Agent",
        "Activation Agent",
    ]


def test_medium_risk_order_has_eight_hour_activation_estimate(monkeypatch) -> None:
    set_risk_prediction(monkeypatch, "Medium", 0.4)

    result = workflow.run_order_workflow(SAMPLE_ORDER)

    assert result["status"] == "completed"
    assert result["predicted_activation_hours"] == 8


def test_high_risk_order_goes_to_manual_review_without_provisioning(monkeypatch) -> None:
    set_risk_prediction(monkeypatch, "High", 0.9)
    monkeypatch.setattr(workflow, "provision_service", fail_if_called)

    result = workflow.run_order_workflow(SAMPLE_ORDER)

    assert result["status"] == "manual_review"
    assert result["approval_required"] is True
    assert result["approved"] is False
    assert result["predicted_activation_hours"] == 24
    assert result["execution_history"][-1]["status"] == "manual_review"
    assert all(
        event["agent"] != "Billing Agent" for event in result["execution_history"]
    )


def test_approved_high_risk_order_resumes_at_approval_gate(monkeypatch) -> None:
    set_risk_prediction(monkeypatch, "High", 0.9)
    pending_approval = workflow.run_order_workflow(SAMPLE_ORDER)
    approved_order = {
        **SAMPLE_ORDER,
        "approval_required": True,
        "approved": False,
        "risk_score": 0.9,
    }

    result = workflow.run_order_workflow(
        approved_order,
        approved=True,
        execution_history=pending_approval["execution_history"],
        resume_from_approval=True,
    )

    assert result["status"] == "completed"
    assert result["approved"] is True
    assert result["service_activated"] is True
    assert result["execution_history"][4]["status"] == "approved"


def test_temporary_provisioning_failures_stop_after_maximum_attempts(
    monkeypatch,
) -> None:
    set_risk_prediction(monkeypatch, "Low", 0.1)
    order = {**SAMPLE_ORDER, "location": "Outage Zone"}

    result = workflow.run_order_workflow(order)
    attempts = [
        event
        for event in result["execution_history"]
        if event["agent"] == "Fulfillment Agent" and "attempt" in event
    ]

    assert result["status"] == "failed"
    assert [event["attempt"] for event in attempts] == [1, 2, 3]
    assert [event["status"] for event in attempts] == [
        "retrying",
        "retrying",
        "failed",
    ]


def test_retry_zone_recovers_on_second_provisioning_attempt(monkeypatch) -> None:
    set_risk_prediction(monkeypatch, "Low", 0.1)
    order = {**SAMPLE_ORDER, "location": "Retry Zone"}

    result = workflow.run_order_workflow(order)
    attempts = [
        event
        for event in result["execution_history"]
        if event["agent"] == "Fulfillment Agent" and "attempt" in event
    ]

    assert result["status"] == "completed"
    assert [event["attempt"] for event in attempts] == [1, 2]
    assert [event["status"] for event in attempts] == ["retrying", "provisioned"]


def test_billing_retry_zone_recovers_and_activates_service(monkeypatch) -> None:
    set_risk_prediction(monkeypatch, "Low", 0.1)
    order = {**SAMPLE_ORDER, "location": "Billing Retry Zone"}

    result = workflow.run_order_workflow(order)
    billing_attempts = [
        event
        for event in result["execution_history"]
        if event["agent"] == "Billing Agent" and "attempt" in event
    ]

    assert result["status"] == "completed"
    assert [event["attempt"] for event in billing_attempts] == [1, 2]
    assert [event["status"] for event in billing_attempts] == [
        "retrying",
        "subscription_created",
    ]
    assert result["service_activated"] is True


def test_persistent_billing_failure_keeps_service_inactive(monkeypatch) -> None:
    set_risk_prediction(monkeypatch, "Low", 0.1)
    order = {**SAMPLE_ORDER, "location": "Billing Outage Zone"}

    result = workflow.run_order_workflow(order)
    billing_attempts = [
        event
        for event in result["execution_history"]
        if event["agent"] == "Billing Agent" and "attempt" in event
    ]

    assert result["status"] == "manual_review"
    assert result["decision"] == "billing_manual_review"
    assert result["billing_subscription_id"] is None
    assert result["service_activated"] is False
    assert [event["attempt"] for event in billing_attempts] == [1, 2, 3]


def test_unavailable_network_stops_before_fulfillment(monkeypatch) -> None:
    monkeypatch.setattr(workflow, "predict_failure_risk", fail_if_called)
    order = {**SAMPLE_ORDER, "location": "Riverton"}

    result = workflow.run_order_workflow(order)

    assert result["status"] == "failed"
    assert result["decision"] == "reject_unavailable_service"
    assert len(result["execution_history"]) == 2


def test_validation_agent_rejects_incomplete_order(monkeypatch) -> None:
    monkeypatch.setattr(workflow, "predict_failure_risk", fail_if_called)
    order = {**SAMPLE_ORDER, "customer_name": ""}

    result = workflow.run_order_workflow(order)

    assert result["status"] == "failed"
    assert result["decision"] == "reject_invalid_order"
    assert len(result["execution_history"]) == 1
