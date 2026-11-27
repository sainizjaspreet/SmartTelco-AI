"""SQLite connection and order persistence helpers."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from dotenv import load_dotenv

load_dotenv()

ORDERS_TABLE_SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    customer_name TEXT NOT NULL,
    email TEXT NOT NULL,
    location TEXT NOT NULL,
    product TEXT NOT NULL,
    bandwidth INTEGER NOT NULL CHECK (bandwidth > 0),
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'processing', 'completed', 'failed', 'manual_review')),
    risk_score REAL,
    predicted_activation_hours INTEGER,
    execution_history TEXT NOT NULL DEFAULT '[]',
    approval_required INTEGER NOT NULL DEFAULT 0,
    approved INTEGER NOT NULL DEFAULT 0,
    billing_subscription_id TEXT,
    service_activated INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Open a database connection and commit or roll back its transaction."""
    database_path = Path(os.getenv("DATABASE_PATH", "data/smarttelco.db"))
    database_path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def initialize_database() -> None:
    """Create or safely upgrade the orders table."""
    with get_connection() as connection:
        connection.execute(ORDERS_TABLE_SCHEMA)
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(orders)").fetchall()
        }
        if "execution_history" not in columns:
            connection.execute(
                "ALTER TABLE orders ADD COLUMN execution_history TEXT NOT NULL DEFAULT '[]'"
            )
        additional_columns = {
            "approval_required": "INTEGER NOT NULL DEFAULT 0",
            "approved": "INTEGER NOT NULL DEFAULT 0",
            "billing_subscription_id": "TEXT",
            "service_activated": "INTEGER NOT NULL DEFAULT 0",
        }
        for column_name, column_definition in additional_columns.items():
            if column_name not in columns:
                connection.execute(
                    f"ALTER TABLE orders ADD COLUMN {column_name} {column_definition}"
                )

        schema_row = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'orders'"
        ).fetchone()
        if schema_row is not None and "manual_review" not in schema_row["sql"]:
            connection.execute("ALTER TABLE orders RENAME TO orders_legacy")
            connection.execute(ORDERS_TABLE_SCHEMA)
            legacy_columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(orders_legacy)"
                ).fetchall()
            }
            preserved_columns = [
                name
                for name in (
                    "order_id",
                    "customer_name",
                    "email",
                    "location",
                    "product",
                    "bandwidth",
                    "status",
                    "risk_score",
                    "predicted_activation_hours",
                    "execution_history",
                    "approval_required",
                    "approved",
                    "billing_subscription_id",
                    "service_activated",
                    "created_at",
                    "updated_at",
                )
                if name in legacy_columns
            ]
            column_list = ", ".join(preserved_columns)
            connection.execute(
                f"INSERT INTO orders ({column_list}) "
                f"SELECT {column_list} FROM orders_legacy"
            )
            connection.execute("DROP TABLE orders_legacy")


def _order_from_row(row: sqlite3.Row) -> dict[str, object]:
    """Convert a database row and decode its execution history."""
    order = dict(row)
    try:
        history = json.loads(str(order["execution_history"]))
    except (KeyError, json.JSONDecodeError) as error:
        raise sqlite3.DatabaseError("Order execution history is invalid.") from error
    if not isinstance(history, list):
        raise sqlite3.DatabaseError("Order execution history must be a list.")
    order["execution_history"] = history
    return order


def create_order(
    customer_name: str,
    email: str,
    location: str,
    product: str,
    bandwidth: int,
) -> dict[str, object]:
    """Insert an order and return the stored order fields."""
    order_id = str(uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO orders (
                order_id, customer_name, email, location, product, bandwidth,
                status, risk_score, predicted_activation_hours, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'pending', NULL, NULL, ?, ?)
            """,
            (
                order_id,
                customer_name,
                email,
                location,
                product,
                bandwidth,
                created_at,
                created_at,
            ),
        )
        row = connection.execute(
            "SELECT * FROM orders WHERE order_id = ?", (order_id,)
        ).fetchone()

    if row is None:
        raise sqlite3.DatabaseError("Created order could not be retrieved.")
    return _order_from_row(row)


def list_orders() -> list[dict[str, object]]:
    """Return all orders, newest first."""
    with get_connection() as connection:
        rows = connection.execute(
            "SELECT * FROM orders ORDER BY created_at DESC, order_id DESC"
        ).fetchall()
    return [_order_from_row(row) for row in rows]


def get_order(order_id: str) -> dict[str, object] | None:
    """Return one order by ID, or None when it does not exist."""
    with get_connection() as connection:
        row = connection.execute(
            "SELECT * FROM orders WHERE order_id = ?", (order_id,)
        ).fetchone()
    return _order_from_row(row) if row is not None else None


def update_order_status(order_id: str, status: str) -> dict[str, object] | None:
    """Update an order's status and timestamp."""
    updated_at = datetime.now(timezone.utc).isoformat()
    with get_connection() as connection:
        cursor = connection.execute(
            "UPDATE orders SET status = ?, updated_at = ? WHERE order_id = ?",
            (status, updated_at, order_id),
        )
        if cursor.rowcount == 0:
            return None

        row = connection.execute(
            "SELECT * FROM orders WHERE order_id = ?", (order_id,)
        ).fetchone()
    return _order_from_row(row) if row is not None else None


def save_workflow_result(
    order_id: str,
    status: str,
    risk_score: float | None,
    predicted_activation_hours: int | None,
    execution_history: list[dict[str, object]],
    approval_required: bool,
    approved: bool,
    billing_subscription_id: str | None,
    service_activated: bool,
) -> dict[str, object] | None:
    """Persist final workflow status, approval, billing, and activation details."""
    updated_at = datetime.now(timezone.utc).isoformat()
    history_json = json.dumps(execution_history)
    with get_connection() as connection:
        cursor = connection.execute(
            """
            UPDATE orders SET
                status = ?,
                risk_score = ?,
                predicted_activation_hours = ?,
                execution_history = ?,
                approval_required = ?,
                approved = ?,
                billing_subscription_id = ?,
                service_activated = ?,
                updated_at = ?
            WHERE order_id = ?
            """,
            (
                status,
                risk_score,
                predicted_activation_hours,
                history_json,
                int(approval_required),
                int(approved),
                billing_subscription_id,
                int(service_activated),
                updated_at,
                order_id,
            ),
        )
        if cursor.rowcount == 0:
            return None

        row = connection.execute(
            "SELECT * FROM orders WHERE order_id = ?", (order_id,)
        ).fetchone()
    return _order_from_row(row) if row is not None else None
