"""Deterministic simulated network and provisioning services."""

from math import ceil

NETWORK_PROFILES = {
    "springfield": {"capacity_mbps": 1500, "api_latency_ms": 80},
    "riverton": {"capacity_mbps": 250, "api_latency_ms": 320},
    "lakeside": {"capacity_mbps": 2000, "api_latency_ms": 60},
    "retry zone": {"capacity_mbps": 1500, "api_latency_ms": 120},
    "outage zone": {"capacity_mbps": 1500, "api_latency_ms": 120},
}
DEFAULT_NETWORK_PROFILE = {"capacity_mbps": 1000, "api_latency_ms": 140}


def check_network_availability(location: str, bandwidth_mbps: int) -> dict[str, object]:
    """Return a simulated capacity and availability result for a location."""
    profile = NETWORK_PROFILES.get(location.strip().casefold(), DEFAULT_NETWORK_PROFILE)
    capacity = profile["capacity_mbps"]
    available = bandwidth_mbps <= capacity
    message = (
        "Requested bandwidth is available."
        if available
        else f"Requested bandwidth exceeds the {capacity} Mbps network capacity."
    )
    return {
        "available": available,
        "network_capacity_mbps": capacity,
        "api_latency_ms": profile["api_latency_ms"],
        "message": message,
    }


def estimate_order_complexity(bandwidth_mbps: int, location: str) -> int:
    """Estimate fulfillment complexity from the product and service location."""
    complexity = 2 + ceil(bandwidth_mbps / 250)
    if location.strip().casefold() not in NETWORK_PROFILES:
        complexity += 1
    return min(10, complexity)


def provision_service(order: dict[str, object], attempt: int) -> dict[str, object]:
    """Simulate temporary provisioning failures for retry and outage test zones."""
    location = str(order["location"]).strip().casefold()
    if location == "outage zone" or (location == "retry zone" and attempt == 1):
        return {
            "success": False,
            "temporary": True,
            "message": "Simulated provisioning service is temporarily unavailable.",
        }

    return {
        "success": True,
        "temporary": False,
        "message": "Service provisioning completed successfully.",
    }


def create_billing_subscription(
    order: dict[str, object],
    attempt: int,
) -> dict[str, object]:
    """Create an idempotent demo subscription without contacting a payment system."""
    location = str(order["location"]).strip().casefold()
    if location == "billing outage zone" or (
        location == "billing retry zone" and attempt == 1
    ):
        return {
            "success": False,
            "temporary": True,
            "message": "Simulated billing service is temporarily unavailable.",
        }

    return {
        "success": True,
        "temporary": False,
        "subscription_id": f"subscription-{order['order_id']}",
        "message": "Simulated billing subscription was created.",
    }


def activate_service(
    order_id: str,
    subscription_id: str,
) -> dict[str, object]:
    """Simulate activation after a billing subscription has been created."""
    return {
        "success": True,
        "message": (
            f"Service for order {order_id} was activated using subscription "
            f"{subscription_id}."
        ),
    }
