"""FastAPI application entry point."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, EmailStr, Field, model_validator

from agents.workflow import run_order_workflow
from backend.catalog import PRODUCT_CATALOG
from backend.database import (
    create_order as save_order,
    get_order as find_order,
    initialize_database,
    list_orders as find_orders,
    save_workflow_result,
)
from backend.llm import LLMSettings, generate_order_insights

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_database()
    yield


class OrderCreate(BaseModel):
    customer_name: str = Field(min_length=2, max_length=100)
    email: EmailStr
    location: str = Field(min_length=2, max_length=200)
    product: str = Field(min_length=1, max_length=100)
    bandwidth: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_product_bandwidth(self) -> "OrderCreate":
        expected_bandwidth = PRODUCT_CATALOG.get(self.product)
        if expected_bandwidth is None:
            choices = ", ".join(PRODUCT_CATALOG)
            raise ValueError(f"Unsupported product. Choose one of: {choices}.")
        if self.bandwidth != expected_bandwidth:
            raise ValueError(
                f"{self.product} requires bandwidth {expected_bandwidth} Mbps."
            )
        return self


class ExecutionEventResponse(BaseModel):
    agent: str
    status: str
    message: str
    timestamp: datetime
    attempt: Optional[int] = None


class OrderResponse(BaseModel):
    order_id: str
    customer_name: str
    email: EmailStr
    location: str
    product: str
    bandwidth: int
    status: Literal["pending", "processing", "completed", "failed", "manual_review"]
    risk_score: Optional[float]
    predicted_activation_hours: Optional[int]
    execution_history: list[ExecutionEventResponse]
    approval_required: bool
    approved: bool
    billing_subscription_id: Optional[str]
    service_activated: bool
    created_at: datetime
    updated_at: datetime


class OrderInsightsResponse(BaseModel):
    issue_explanation: str
    customer_summary: str
    used_llm: bool
    notice: str


app = FastAPI(
    title="SmartTelco AI",
    description="Agentic BSS automation and intelligent service fulfillment.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Report that the API is running."""
    return {"status": "ok"}


@app.post("/orders", response_model=OrderResponse, status_code=status.HTTP_201_CREATED)
def create_order(order: OrderCreate) -> dict[str, object]:
    """Validate and save a new simulated telecom service order."""
    try:
        return save_order(
            customer_name=order.customer_name.strip(),
            email=str(order.email),
            location=order.location.strip(),
            product=order.product,
            bandwidth=order.bandwidth,
        )
    except sqlite3.Error as error:
        logger.exception("Could not create order")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not save the order. Please try again.",
        ) from error


@app.get("/orders", response_model=list[OrderResponse])
def get_orders() -> list[dict[str, object]]:
    """Return all service orders, newest first."""
    try:
        return find_orders()
    except sqlite3.Error as error:
        logger.exception("Could not list orders")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retrieve orders. Please try again.",
        ) from error


@app.get("/orders/{order_id}", response_model=OrderResponse)
def get_order(order_id: str) -> dict[str, object]:
    """Return a single order by its ID."""
    try:
        order = find_order(order_id)
    except sqlite3.Error as error:
        logger.exception("Could not retrieve order %s", order_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retrieve the order. Please try again.",
        ) from error

    if order is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Order '{order_id}' was not found.",
        )
    return order


@app.post("/orders/{order_id}/insights", response_model=OrderInsightsResponse)
def get_order_insights(
    order_id: str,
    settings: Optional[LLMSettings] = None,
) -> dict[str, object]:
    """Explain an order without exposing or persisting LLM credentials."""
    try:
        order = find_order(order_id)
    except sqlite3.Error as error:
        logger.exception("Could not retrieve order %s for insights", order_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retrieve the order. Please try again.",
        ) from error

    if order is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Order '{order_id}' was not found.",
        )
    return generate_order_insights(order, settings)


@app.post("/orders/{order_id}/process", response_model=OrderResponse)
def process_order(order_id: str) -> dict[str, object]:
    """Run the order through validation, qualification, and fulfillment agents."""
    try:
        order = find_order(order_id)
        if order is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Order '{order_id}' was not found.",
            )
        if order["status"] == "processing":
            return order
        if order["status"] == "manual_review":
            if order["approval_required"] and not order["approved"]:
                detail = "This high-risk order requires approval before processing."
            else:
                detail = "Use the billing retry endpoint to safely retry billing."
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=detail,
            )
        if order["status"] != "pending":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Order cannot be processed from status '{order['status']}'.",
            )

        result = run_order_workflow(order)
        updated_order = save_workflow_result(
            order_id=order_id,
            status=result["status"],
            risk_score=result.get("risk_score"),
            predicted_activation_hours=result.get("predicted_activation_hours"),
            execution_history=result.get("execution_history", []),
            approval_required=bool(result.get("approval_required", False)),
            approved=bool(result.get("approved", False)),
            billing_subscription_id=result.get("billing_subscription_id"),
            service_activated=bool(result.get("service_activated", False)),
        )
    except sqlite3.Error as error:
        logger.exception("Could not persist processing result for order %s", order_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not process the order. Please try again.",
        ) from error

    if updated_order is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Order '{order_id}' was not found.",
        )
    return updated_order


@app.post("/orders/{order_id}/approve", response_model=OrderResponse)
def approve_order(order_id: str) -> dict[str, object]:
    """Record operator approval and resume a high-risk order at the approval step."""
    try:
        order = find_order(order_id)
        if order is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Order '{order_id}' was not found.",
            )
        if (
            order["status"] != "manual_review"
            or not order["approval_required"]
            or order["approved"]
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This order is not awaiting high-risk approval.",
            )

        result = run_order_workflow(
            order,
            approved=True,
            execution_history=order["execution_history"],
            resume_from_approval=True,
        )
        updated_order = save_workflow_result(
            order_id=order_id,
            status=result["status"],
            risk_score=result.get("risk_score"),
            predicted_activation_hours=result.get("predicted_activation_hours"),
            execution_history=result.get("execution_history", []),
            approval_required=bool(result.get("approval_required", True)),
            approved=bool(result.get("approved", True)),
            billing_subscription_id=result.get("billing_subscription_id"),
            service_activated=bool(result.get("service_activated", False)),
        )
    except sqlite3.Error as error:
        logger.exception("Could not save approval for order %s", order_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not approve the order. Please try again.",
        ) from error

    if updated_order is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Order '{order_id}' was not found.",
        )
    return updated_order


@app.post("/orders/{order_id}/billing/retry", response_model=OrderResponse)
def retry_billing(order_id: str) -> dict[str, object]:
    """Safely retry billing for an inactive order awaiting manual review."""
    try:
        order = find_order(order_id)
        if order is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Order '{order_id}' was not found.",
            )
        approval_is_resolved = not order["approval_required"] or order["approved"]
        if (
            order["status"] != "manual_review"
            or not approval_is_resolved
            or order["service_activated"]
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This order is not eligible for a billing retry.",
            )

        result = run_order_workflow(
            order,
            execution_history=order["execution_history"],
            resume_from_billing=True,
        )
        updated_order = save_workflow_result(
            order_id=order_id,
            status=result["status"],
            risk_score=result.get("risk_score"),
            predicted_activation_hours=result.get("predicted_activation_hours"),
            execution_history=result.get("execution_history", []),
            approval_required=bool(result.get("approval_required", False)),
            approved=bool(result.get("approved", False)),
            billing_subscription_id=result.get("billing_subscription_id"),
            service_activated=bool(result.get("service_activated", False)),
        )
    except sqlite3.Error as error:
        logger.exception("Could not retry billing for order %s", order_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Could not retry billing. Please try again.",
        ) from error

    if updated_order is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Order '{order_id}' was not found.",
        )
    return updated_order
