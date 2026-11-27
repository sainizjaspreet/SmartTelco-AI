from backend.llm import LLMSettings, generate_order_insights

SAMPLE_ORDER = {
    "order_id": "demo-order",
    "product": "Fiber 500 Mbps",
    "bandwidth": 500,
    "location": "Springfield",
    "status": "manual_review",
    "risk_score": 0.9,
    "service_activated": False,
    "execution_history": [
        {
            "agent": "Approval Agent",
            "status": "manual_review",
            "message": "Approval is required before provisioning.",
        }
    ],
}


def test_missing_key_returns_deterministic_fallback() -> None:
    result = generate_order_insights(
        SAMPLE_ORDER,
        LLMSettings(api_key=""),
    )

    assert result["used_llm"] is False
    assert "needs review" in result["customer_summary"]
    assert result["issue_explanation"] == (
        "Approval is required before provisioning."
    )
    assert "No API key" in result["notice"]


def test_llm_settings_use_environment_defaults(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai_compatible")
    monkeypatch.setenv("LLM_MODEL", "demo-model")
    monkeypatch.setenv("OPENAI_API_KEY", "demo-environment-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://llm.example/v1")

    settings = LLMSettings()

    assert settings.provider == "openai_compatible"
    assert settings.model_name == "demo-model"
    assert settings.api_key.get_secret_value() == "demo-environment-key"
    assert settings.api_base_url == "https://llm.example/v1"
    assert "demo-environment-key" not in repr(settings)


def test_llm_failure_uses_fallback_without_logging_secret(
    monkeypatch, caplog
) -> None:
    secret = "demo-secret-never-log"

    class FailingChat:
        def __init__(self, **kwargs) -> None:
            assert kwargs["api_key"] == secret

        def invoke(self, _messages):
            raise TimeoutError(secret)

    monkeypatch.setattr("backend.llm.ChatOpenAI", FailingChat)
    result = generate_order_insights(
        SAMPLE_ORDER,
        LLMSettings(api_key=secret),
    )

    assert result["used_llm"] is False
    assert "LLM is unavailable" in result["notice"]
    assert secret not in str(result)
    assert secret not in caplog.text


def test_llm_generates_only_explanatory_text(monkeypatch) -> None:
    class FakeResponse:
        def __init__(self, content: str) -> None:
            self.content = content

    class FakeChat:
        def __init__(self, **_kwargs) -> None:
            self.call_count = 0

        def invoke(self, _messages):
            self.call_count += 1
            return FakeResponse(
                "Summary text." if self.call_count == 1 else "Explanation text."
            )

    monkeypatch.setattr("backend.llm.ChatOpenAI", FakeChat)
    result = generate_order_insights(
        SAMPLE_ORDER,
        LLMSettings(api_key="demo-key"),
    )

    assert result["used_llm"] is True
    assert result["customer_summary"] == "Summary text."
    assert result["issue_explanation"] == "Explanation text."
    assert "decisions remain application-controlled" in result["notice"]
