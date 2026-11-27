"""LangGraph workflow for validated, approved, and fulfilled service orders."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from agents.services import (
    activate_service,
    check_network_availability,
    create_billing_subscription,
    estimate_order_complexity,
    provision_service,
)
from backend.catalog import PRODUCT_CATALOG
from ml.predict import predict_failure_risk

MAX_PROVISIONING_ATTEMPTS = 3
MAX_BILLING_ATTEMPTS = 3
ACTIVATION_HOURS_BY_RISK = {"Low": 2, "Medium": 8, "High": 24}


class ExecutionEvent(TypedDict, total=False):
    agent: str
    status: str
    message: str
    timestamp: str
    attempt: int


class OrderWorkflowState(TypedDict, total=False):
    order: dict[str, object]
    status: str
    network: dict[str, object]
    risk_score: Optional[float]
    risk_level: str
    predicted_activation_hours: Optional[int]
    decision: str
    approval_required: bool
    approved: bool
    provisioning_succeeded: bool
    billing_succeeded: bool
    billing_subscription_id: Optional[str]
    service_activated: bool
    resume_from_approval: bool
    resume_from_billing: bool
    execution_history: list[ExecutionEvent]


def _event(
    agent: str,
    status: str,
    message: str,
    attempt: Optional[int] = None,
) -> ExecutionEvent:
    event: ExecutionEvent = {
        "agent": agent,
        "status": status,
        "message": message,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    if attempt is not None:
        event["attempt"] = attempt
    return event


def validate_order_agent(state: OrderWorkflowState) -> dict[str, object]:
    """Validate required customer and product information before qualification."""
    order = state["order"]
    errors = []
    for field in ("customer_name", "email", "location", "product", "bandwidth"):
        if order.get(field) is None or str(order[field]).strip() == "":
            errors.append(f"{field} is required")

    email = str(order.get("email", ""))
    if email and ("@" not in email or "." not in email.rsplit("@", 1)[-1]):
        errors.append("email is not valid")

    product = str(order.get("product", ""))
    expected_bandwidth = PRODUCT_CATALOG.get(product)
    if expected_bandwidth is None:
        errors.append("product is not in the simulated catalog")
    else:
        try:
            bandwidth = int(order.get("bandwidth", 0))
        except (TypeError, ValueError):
            bandwidth = 0
        if bandwidth != expected_bandwidth:
            errors.append("bandwidth does not match the selected product")

    history = list(state.get("execution_history", []))
    if errors:
        return {
            "status": "failed",
            "decision": "reject_invalid_order",
            "execution_history": [
                *history,
                _event("Order Validation Agent", "failed", "; ".join(errors)),
            ],
        }

    return {
        "status": "processing",
        "execution_history": [
            *history,
            _event(
                "Order Validation Agent",
                "passed",
                "Required customer and product details are valid.",
            ),
        ],
    }


def qualify_service_agent(state: OrderWorkflowState) -> dict[str, object]:
    """Check simulated network availability and capacity for the requested service."""
    order = state["order"]
    network = check_network_availability(
        str(order["location"]),
        int(order["bandwidth"]),
    )
    history = list(state.get("execution_history", []))
    available = bool(network["available"])
    return {
        "network": network,
        "status": "processing" if available else "failed",
        "decision": "continue" if available else "reject_unavailable_service",
        "execution_history": [
            *history,
            _event(
                "Service Qualification Agent",
                "passed" if available else "failed",
                str(network["message"]),
            ),
        ],
    }


def fulfillment_agent(state: OrderWorkflowState) -> dict[str, object]:
    """Assess failure risk and request approval before high-risk fulfillment."""
    order = state["order"]
    network = state["network"]
    features = {
        "network_capacity_mbps": network["network_capacity_mbps"],
        "bandwidth_mbps": order["bandwidth"],
        "api_latency_ms": network["api_latency_ms"],
        "order_complexity": estimate_order_complexity(
            int(order["bandwidth"]),
            str(order["location"]),
        ),
    }
    prediction = predict_failure_risk(features)
    risk_score = float(prediction["failure_probability"])
    risk_level = str(prediction["risk_level"])
    factors = prediction["contributing_factors"]
    details = (
        " ".join(str(item) for item in factors)
        if factors
        else "No major risk factors were identified."
    )
    history = list(state.get("execution_history", []))
    history.append(
        _event(
            "Fulfillment Agent",
            "risk_assessed",
            f"Predicted failure risk is {risk_level.lower()} "
            f"({risk_score:.1%}). {details}",
        )
    )
    approval_required = risk_level == "High"
    return {
        "status": "processing",
        "risk_score": risk_score,
        "risk_level": risk_level,
        "predicted_activation_hours": ACTIVATION_HOURS_BY_RISK[risk_level],
        "approval_required": approval_required,
        "decision": "request_approval" if approval_required else "proceed",
        "execution_history": history,
    }


def approval_agent(state: OrderWorkflowState) -> dict[str, object]:
    """Pause high-risk orders until an operator explicitly approves them."""
    history = list(state.get("execution_history", []))
    if not state.get("approved", False):
        return {
            "status": "manual_review",
            "decision": "awaiting_approval",
            "execution_history": [
                *history,
                _event(
                    "Approval Agent",
                    "manual_review",
                    "High-risk order requires explicit approval before provisioning.",
                ),
            ],
        }

    return {
        "status": "processing",
        "decision": "approved",
        "execution_history": [
            *history,
            _event(
                "Approval Agent",
                "approved",
                "An operator approved this high-risk order.",
            ),
        ],
    }


def provision_order_agent(state: OrderWorkflowState) -> dict[str, object]:
    """Provision the service and retry temporary failures at most three times."""
    order = state["order"]
    history = list(state.get("execution_history", []))
    for attempt in range(1, MAX_PROVISIONING_ATTEMPTS + 1):
        result = provision_service(order, attempt)
        if result["success"]:
            history.append(
                _event(
                    "Fulfillment Agent",
                    "provisioned",
                    str(result["message"]),
                    attempt,
                )
            )
            return {
                "status": "processing",
                "provisioning_succeeded": True,
                "execution_history": history,
            }

        temporary = bool(result["temporary"])
        will_retry = temporary and attempt < MAX_PROVISIONING_ATTEMPTS
        history.append(
            _event(
                "Fulfillment Agent",
                "retrying" if will_retry else "failed",
                str(result["message"]),
                attempt,
            )
        )
        if not will_retry:
            return {
                "status": "failed",
                "decision": "provisioning_failed",
                "provisioning_succeeded": False,
                "execution_history": history,
            }

    return {
        "status": "failed",
        "decision": "provisioning_failed",
        "provisioning_succeeded": False,
        "execution_history": history,
    }


def billing_agent(state: OrderWorkflowState) -> dict[str, object]:
    """Create a simulated, idempotent billing subscription with bounded retries."""
    order = state["order"]
    history = list(state.get("execution_history", []))
    for attempt in range(1, MAX_BILLING_ATTEMPTS + 1):
        result = create_billing_subscription(order, attempt)
        if result["success"]:
            subscription_id = str(result["subscription_id"])
            history.append(
                _event(
                    "Billing Agent",
                    "subscription_created",
                    str(result["message"]),
                    attempt,
                )
            )
            return {
                "status": "processing",
                "decision": "billing_succeeded",
                "billing_succeeded": True,
                "billing_subscription_id": subscription_id,
                "execution_history": history,
            }

        temporary = bool(result["temporary"])
        will_retry = temporary and attempt < MAX_BILLING_ATTEMPTS
        history.append(
            _event(
                "Billing Agent",
                "retrying" if will_retry else "manual_review",
                str(result["message"]),
                attempt,
            )
        )
        if not will_retry:
            history.append(
                _event(
                    "Billing Agent",
                    "manual_review",
                    "Billing could not be completed; service remains inactive.",
                )
            )
            return {
                "status": "manual_review",
                "decision": "billing_manual_review",
                "billing_succeeded": False,
                "billing_subscription_id": None,
                "execution_history": history,
            }

    return {
        "status": "manual_review",
        "decision": "billing_manual_review",
        "billing_succeeded": False,
        "billing_subscription_id": None,
        "execution_history": history,
    }


def activate_service_agent(state: OrderWorkflowState) -> dict[str, object]:
    """Activate the service only after billing has produced a subscription."""
    order = state["order"]
    subscription_id = state["billing_subscription_id"]
    result = activate_service(str(order["order_id"]), str(subscription_id))
    history = list(state.get("execution_history", []))
    if not result["success"]:
        history.append(
            _event("Activation Agent", "failed", str(result["message"]))
        )
        return {
            "status": "manual_review",
            "decision": "activation_manual_review",
            "service_activated": False,
            "execution_history": history,
        }

    history.append(
        _event("Activation Agent", "activated", str(result["message"]))
    )
    return {
        "status": "completed",
        "decision": "completed",
        "service_activated": True,
        "execution_history": history,
    }


def _select_start_node(state: OrderWorkflowState) -> str:
    if state.get("resume_from_approval", False):
        return "approval"
    if state.get("resume_from_billing", False):
        return "billing"
    return "validation"


def _after_validation(state: OrderWorkflowState) -> str:
    return "continue" if state["status"] == "processing" else "stop"


def _after_qualification(state: OrderWorkflowState) -> str:
    return "continue" if state["decision"] == "continue" else "stop"


def _after_risk_assessment(state: OrderWorkflowState) -> str:
    return "approval" if state["approval_required"] else "provision"


def _after_approval(state: OrderWorkflowState) -> str:
    return "provision" if state["decision"] == "approved" else "stop"


def _after_provisioning(state: OrderWorkflowState) -> str:
    return "billing" if state["provisioning_succeeded"] else "stop"


def _after_billing(state: OrderWorkflowState) -> str:
    return "activate" if state["billing_succeeded"] else "stop"


def build_order_workflow():
    """Build and compile validation, risk, approval, billing, and activation nodes."""
    graph = StateGraph(OrderWorkflowState)
    graph.add_node("validate_order", validate_order_agent)
    graph.add_node("qualify_service", qualify_service_agent)
    graph.add_node("assess_risk", fulfillment_agent)
    graph.add_node("approval", approval_agent)
    graph.add_node("provision", provision_order_agent)
    graph.add_node("billing", billing_agent)
    graph.add_node("activate", activate_service_agent)

    graph.add_conditional_edges(
        START,
        _select_start_node,
        {
            "validation": "validate_order",
            "approval": "approval",
            "billing": "billing",
        },
    )
    graph.add_conditional_edges(
        "validate_order",
        _after_validation,
        {"continue": "qualify_service", "stop": END},
    )
    graph.add_conditional_edges(
        "qualify_service",
        _after_qualification,
        {"continue": "assess_risk", "stop": END},
    )
    graph.add_conditional_edges(
        "assess_risk",
        _after_risk_assessment,
        {"approval": "approval", "provision": "provision"},
    )
    graph.add_conditional_edges(
        "approval",
        _after_approval,
        {"provision": "provision", "stop": END},
    )
    graph.add_conditional_edges(
        "provision",
        _after_provisioning,
        {"billing": "billing", "stop": END},
    )
    graph.add_conditional_edges(
        "billing",
        _after_billing,
        {"activate": "activate", "stop": END},
    )
    graph.add_edge("activate", END)
    return graph.compile()


order_workflow = build_order_workflow()


def run_order_workflow(
    order: dict[str, object],
    *,
    approved: Optional[bool] = None,
    execution_history: Optional[list[ExecutionEvent]] = None,
    resume_from_approval: bool = False,
    resume_from_billing: bool = False,
) -> OrderWorkflowState:
    """Run a new order or safely resume its approval/billing step."""
    approved_value = (
        bool(order.get("approved", False)) if approved is None else approved
    )
    state: OrderWorkflowState = {
        "order": order,
        "status": str(order.get("status", "pending")),
        "approved": approved_value,
        "approval_required": bool(order.get("approval_required", False)),
        "risk_score": order.get("risk_score"),
        "predicted_activation_hours": order.get("predicted_activation_hours"),
        "billing_subscription_id": order.get("billing_subscription_id"),
        "service_activated": bool(order.get("service_activated", False)),
        "resume_from_approval": resume_from_approval,
        "resume_from_billing": resume_from_billing,
        "execution_history": execution_history
        if execution_history is not None
        else list(order.get("execution_history", [])),
    }
    return order_workflow.invoke(state)
