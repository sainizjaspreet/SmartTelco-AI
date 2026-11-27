import sqlite3

from backend.database import get_order, initialize_database, save_workflow_result


def test_database_migration_preserves_orders_and_adds_workflow_fields(
    tmp_path, monkeypatch
) -> None:
    database_path = tmp_path / "existing.db"
    monkeypatch.setenv("DATABASE_PATH", str(database_path))

    connection = sqlite3.connect(database_path)
    connection.execute(
        """
        CREATE TABLE orders (
            order_id TEXT PRIMARY KEY,
            customer_name TEXT NOT NULL,
            email TEXT NOT NULL,
            location TEXT NOT NULL,
            product TEXT NOT NULL,
            bandwidth INTEGER NOT NULL CHECK (bandwidth > 0),
            status TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'processing', 'completed', 'failed')),
            risk_score REAL,
            predicted_activation_hours INTEGER,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        INSERT INTO orders VALUES (
            'existing-order', 'Avery Customer', 'avery@example.com',
            'Springfield', 'Fiber 500 Mbps', 500, 'pending', NULL, NULL,
            '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00'
        )
        """
    )
    connection.commit()
    connection.close()

    initialize_database()
    migrated_order = get_order("existing-order")
    updated_order = save_workflow_result(
        order_id="existing-order",
        status="manual_review",
        risk_score=0.9,
        predicted_activation_hours=24,
        execution_history=[
            {
                "agent": "Fulfillment Agent",
                "status": "manual_review",
                "message": "Review required.",
                "timestamp": "2026-01-01T00:00:00+00:00",
            }
        ],
        approval_required=True,
        approved=False,
        billing_subscription_id=None,
        service_activated=False,
    )

    assert migrated_order is not None
    assert migrated_order["execution_history"] == []
    assert updated_order is not None
    assert updated_order["status"] == "manual_review"
    assert updated_order["risk_score"] == 0.9
    assert updated_order["predicted_activation_hours"] == 24
    assert updated_order["execution_history"][0]["status"] == "manual_review"
