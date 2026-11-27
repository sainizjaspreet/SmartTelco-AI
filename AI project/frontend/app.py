"""Streamlit operations dashboard for simulated telecom service orders."""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import requests
import streamlit as st
from dotenv import load_dotenv

from backend.catalog import PRODUCT_CATALOG

load_dotenv()

st.set_page_config(page_title="SmartTelco AI", page_icon="📡", layout="wide")

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")


def request_api(
    method: str,
    path: str,
    *,
    timeout: int = 10,
    **kwargs: Any,
) -> tuple[Any | None, str | None]:
    """Call the backend and return either decoded JSON or a user-safe error."""
    try:
        response = requests.request(
            method,
            f"{API_BASE_URL}{path}",
            timeout=timeout,
            **kwargs,
        )
    except requests.RequestException:
        return None, "Could not reach the SmartTelco API. Check that the backend is running."

    if not response.ok:
        try:
            detail = response.json().get("detail")
        except (ValueError, AttributeError):
            detail = None
        return None, str(detail or f"API request failed ({response.status_code}).")

    try:
        return response.json(), None
    except ValueError:
        return None, "The SmartTelco API returned an invalid response."


def order_path(order_id: str) -> str:
    """Build a safely encoded path for an order-specific API endpoint."""
    return f"/orders/{quote(order_id, safe='')}"


def action_button(label: str, action_path: str, key: str) -> None:
    """Run an order action and refresh the dashboard after success."""
    if st.button(label, key=key, type="primary"):
        with st.spinner(f"{label}..."):
            result, error = request_api("POST", action_path)
        if error:
            st.error(error)
        else:
            st.session_state.pop("order_insights", None)
            st.session_state["dashboard_notice"] = f"{label} finished successfully."
            st.rerun()


st.session_state.setdefault("llm_provider", os.getenv("LLM_PROVIDER", "openai"))
st.session_state.setdefault("llm_model_name", os.getenv("LLM_MODEL", "gpt-4o-mini"))
st.session_state.setdefault("llm_api_key", os.getenv("OPENAI_API_KEY", ""))
st.session_state.setdefault("llm_api_base_url", os.getenv("OPENAI_BASE_URL", ""))

with st.sidebar:
    st.header("Optional LLM settings")
    st.selectbox(
        "LLM provider",
        options=["openai", "openai_compatible"],
        key="llm_provider",
        help="Choose OpenAI or an OpenAI-compatible endpoint.",
    )
    st.text_input("Model name", key="llm_model_name")
    st.text_input("API key", type="password", key="llm_api_key")
    st.text_input(
        "API base URL (optional)",
        key="llm_api_base_url",
        help="Required for an OpenAI-compatible provider.",
    )
    st.caption("Your entered API key is kept in this Streamlit session only.")

st.title("SmartTelco AI")
st.caption("Agentic BSS Automation & Intelligent Service Fulfillment Platform")
st.write(
    "Create and track simulated telecom orders from service qualification "
    "through provisioning, billing, and activation."
)

notice = st.session_state.pop("dashboard_notice", None)
if notice:
    st.success(notice)

with st.spinner("Loading order history..."):
    orders, orders_error = request_api("GET", "/orders")

if orders_error:
    st.error(orders_error)
    orders = []

total_orders = len(orders)
active_services = sum(bool(order["service_activated"]) for order in orders)
attention_orders = sum(
    order["status"] in {"failed", "manual_review"} for order in orders
)
pending_orders = sum(
    order["status"] in {"pending", "processing"} for order in orders
)
summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
summary_col1.metric("Total orders", total_orders)
summary_col2.metric("Services activated", active_services)
summary_col3.metric("Needs attention", attention_orders)
summary_col4.metric("In progress", pending_orders)

create_tab, detail_tab, history_tab = st.tabs(
    ["New order", "Order operations", "Order history"]
)

with create_tab:
    st.subheader("Create a telecom service order")
    with st.form("create_order_form"):
        customer_col, email_col = st.columns(2)
        customer_name = customer_col.text_input("Customer name")
        email = email_col.text_input("Email")

        location_col, product_col, bandwidth_col = st.columns(3)
        location = location_col.text_input("Service location", value="Springfield")
        product = product_col.selectbox("Product", options=list(PRODUCT_CATALOG))
        bandwidth = bandwidth_col.number_input(
            "Bandwidth (Mbps)",
            min_value=1,
            max_value=10000,
            step=50,
            value=PRODUCT_CATALOG[product],
            key=f"bandwidth_{product}",
        )
        submitted = st.form_submit_button("Create order", type="primary")

    if submitted:
        payload = {
            "customer_name": customer_name.strip(),
            "email": email.strip(),
            "location": location.strip(),
            "product": product,
            "bandwidth": bandwidth,
        }
        with st.spinner("Creating your service order..."):
            created_order, error = request_api("POST", "/orders", json=payload)
        if error:
            st.error(error)
        else:
            st.session_state["selected_order_id"] = created_order["order_id"]
            st.session_state["dashboard_notice"] = (
                f"Order {created_order['order_id']} was created."
            )
            st.rerun()

with detail_tab:
    st.subheader("Order operations")
    order_ids = [str(order["order_id"]) for order in orders]
    if not order_ids:
        st.info("No orders yet. Create an order to begin.")
    else:
        previous_selection = st.session_state.get("selected_order_id")
        default_index = (
            order_ids.index(previous_selection)
            if previous_selection in order_ids
            else 0
        )
        selected_order_id = st.selectbox(
            "Select an order",
            options=order_ids,
            index=default_index,
            key="selected_order_id",
        )

        with st.spinner("Loading order details..."):
            order, order_error = request_api("GET", order_path(selected_order_id))
        if order_error:
            st.error(order_error)
        else:
            customer_col, product_col, location_col = st.columns(3)
            customer_col.write(f"**Customer:** {order['customer_name']}")
            customer_col.write(f"**Email:** {order['email']}")
            product_col.write(f"**Product:** {order['product']}")
            product_col.write(f"**Bandwidth:** {order['bandwidth']} Mbps")
            location_col.write(f"**Location:** {order['location']}")
            location_col.write(f"**Order ID:** `{order['order_id']}`")

            risk_score = order.get("risk_score")
            risk_display = (
                f"{float(risk_score):.0%}" if risk_score is not None else "Not assessed"
            )
            activation_hours = order.get("predicted_activation_hours")
            activation_display = (
                f"{activation_hours} hours"
                if activation_hours is not None
                else "Pending assessment"
            )
            metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
            metric_col1.metric("Order status", order["status"].replace("_", " ").title())
            metric_col2.metric("Failure risk", risk_display)
            metric_col3.metric("Predicted activation", activation_display)
            metric_col4.metric(
                "Service",
                "Activated" if order["service_activated"] else "Not active",
            )

            if order["status"] == "pending":
                action_button(
                    "Process order",
                    f"{order_path(selected_order_id)}/process",
                    "process_order",
                )
            elif (
                order["status"] == "manual_review"
                and order["approval_required"]
                and not order["approved"]
            ):
                st.warning("This high-risk order requires operator approval.")
                action_button(
                    "Approve and continue",
                    f"{order_path(selected_order_id)}/approve",
                    "approve_order",
                )
            elif (
                order["status"] == "manual_review"
                and not order["service_activated"]
            ):
                st.warning("The order needs attention before service activation.")
                action_button(
                    "Retry billing",
                    f"{order_path(selected_order_id)}/billing/retry",
                    "retry_billing",
                )

            st.divider()
            st.subheader("Provisioning and billing results")
            history = order.get("execution_history", [])
            provisioning_events = [
                event
                for event in history
                if event.get("agent") == "Fulfillment Agent"
                and event.get("status") in {"provisioned", "retrying", "failed"}
            ]
            billing_events = [
                event
                for event in history
                if event.get("agent") == "Billing Agent"
            ]
            result_col1, result_col2 = st.columns(2)
            with result_col1:
                st.markdown("**Provisioning**")
                if provisioning_events:
                    event = provisioning_events[-1]
                    st.write(f"Status: **{event['status'].replace('_', ' ').title()}**")
                    st.write(event["message"])
                    if event.get("attempt"):
                        st.caption(f"Attempt {event['attempt']}")
                else:
                    st.caption("Provisioning has not started.")
            with result_col2:
                st.markdown("**Billing**")
                if order.get("billing_subscription_id"):
                    st.write("Status: **Subscription created**")
                    st.write(
                        f"Subscription ID: `{order['billing_subscription_id']}`"
                    )
                elif billing_events:
                    event = billing_events[-1]
                    st.write(f"Status: **{event['status'].replace('_', ' ').title()}**")
                    st.write(event["message"])
                    if event.get("attempt"):
                        st.caption(f"Attempt {event['attempt']}")
                else:
                    st.caption("Billing has not started.")

            st.subheader("Agent execution history")
            if history:
                st.dataframe(
                    [
                        {
                            "Agent": event.get("agent", ""),
                            "Status": event.get("status", "").replace("_", " ").title(),
                            "Message": event.get("message", ""),
                            "Attempt": event.get("attempt", ""),
                            "Time": event.get("timestamp", ""),
                        }
                        for event in history
                    ],
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.caption("No workflow events recorded yet.")

            st.divider()
            st.subheader("Order explanation")
            if st.button(
                "Explain order and generate customer summary",
                key="generate_order_insights",
            ):
                settings_payload = {
                    "provider": st.session_state["llm_provider"],
                    "model_name": st.session_state["llm_model_name"],
                    "api_key": st.session_state["llm_api_key"],
                    "api_base_url": st.session_state["llm_api_base_url"] or None,
                }
                with st.spinner("Preparing order explanation..."):
                    insights, error = request_api(
                        "POST",
                        f"{order_path(selected_order_id)}/insights",
                        timeout=40,
                        json=settings_payload,
                    )
                if error:
                    st.error(error)
                else:
                    st.session_state["order_insights"] = {
                        "order_id": selected_order_id,
                        "result": insights,
                    }

            saved_insights = st.session_state.get("order_insights")
            if saved_insights and saved_insights["order_id"] == selected_order_id:
                insights = saved_insights["result"]
                st.write("**Customer-friendly summary**")
                st.write(insights["customer_summary"])
                st.write("**Order explanation**")
                st.write(insights["issue_explanation"])
                if insights["used_llm"]:
                    st.caption(insights["notice"])
                else:
                    st.info(insights["notice"])

with history_tab:
    st.subheader("Order history")
    if orders:
        st.dataframe(
            [
                {
                    "Order ID": order["order_id"],
                    "Customer": order["customer_name"],
                    "Product": order["product"],
                    "Location": order["location"],
                    "Status": order["status"].replace("_", " ").title(),
                    "Failure risk": (
                        f"{float(order['risk_score']):.0%}"
                        if order.get("risk_score") is not None
                        else "Not assessed"
                    ),
                    "Predicted activation": (
                        f"{order['predicted_activation_hours']} hours"
                        if order.get("predicted_activation_hours") is not None
                        else "Pending"
                    ),
                    "Service active": "Yes" if order["service_activated"] else "No",
                }
                for order in orders
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No orders have been created yet.")
