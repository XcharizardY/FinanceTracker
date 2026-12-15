"""Unit tests for the offline AI and statistical engine."""

from __future__ import annotations

import json
import os
import sys

import pandas as pd
import pytest

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import ai_features


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Date": "2026-01-01", "Type": "Income", "Category": "Salary", "Account": "Bank", "Amount": 3000.0, "Description": "Monthly salary"},
            {"Date": "2026-01-02", "Type": "Expense", "Category": "Food", "Account": "Cash", "Amount": 12.0, "Description": "Coffee"},
            {"Date": "2026-01-03", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 15.0, "Description": "Lunch"},
            {"Date": "2026-01-04", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 14.0, "Description": "Dinner"},
            {"Date": "2026-01-05", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 500.0, "Description": "Catering outlier"},
            {"Date": "2026-02-01", "Type": "Expense", "Category": "Bills", "Account": "Bank", "Amount": 120.0, "Description": "Electric bill"},
            {"Date": "2026-02-01", "Type": "Expense", "Category": "Bills", "Account": "Bank", "Amount": 120.0, "Description": "Electric bill"},
        ]
    )


def _ranking_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Date": "2026-01-01", "Type": "Expense", "Category": "Bills", "Account": "Bank", "Amount": 200.0, "Description": "Rent"},
            {"Date": "2026-01-02", "Type": "Expense", "Category": "Food", "Account": "Cash", "Amount": 10.0, "Description": "Coffee"},
            {"Date": "2026-01-03", "Type": "Expense", "Category": "Food", "Account": "Cash", "Amount": 10.0, "Description": "Lunch"},
            {"Date": "2026-01-04", "Type": "Expense", "Category": "Food", "Account": "Cash", "Amount": 10.0, "Description": "Dinner"},
            {"Date": "2026-02-01", "Type": "Income", "Category": "Salary", "Account": "Bank", "Amount": 500.0, "Description": "Salary"},
        ]
    )


def test_suggest_category_offline(monkeypatch) -> None:
    monkeypatch.setattr(ai_features, "_get_api_key", lambda: None)
    cats = ["Salary", "Food", "Transport", "Bills", "Other"]
    assert ai_features.suggest_category("Starbucks coffee", cats) == "Food"
    assert ai_features.suggest_category("Uber airport ride", cats) == "Transport"
    assert ai_features.suggest_category("Unknown item xyz", cats) == "Other"


def test_analyze_spending_and_budget_advice_offline(monkeypatch) -> None:
    monkeypatch.setattr(ai_features, "_get_api_key", lambda: None)
    df = _sample_df()

    insights = ai_features.analyze_spending(df)
    assert "Net Cash Flow" in insights
    assert "Food" in insights

    advice = ai_features.budget_advice(df, {"Bills": 100.0, "Food": 500.0})
    assert "2026-02" in advice
    assert "OVER BUDGET" in advice


def test_spending_facts_separate_top_amount_from_most_frequent() -> None:
    facts = ai_features._spending_facts(_ranking_df())
    text = "\n".join(facts)

    assert "Top expense categories by amount: Bills ($200.00, 87%, 1 tx)" in text
    assert "Most frequent expense category: Food (3 transactions, $30.00)" in text
    assert "Income by category: Salary ($500.00)" in text
    assert "Account net cash flow: Bank +$300.00" in text


def test_analyze_spending_puts_verified_snapshot_first(monkeypatch) -> None:
    captured: dict[str, str] = {}

    def fake_call(messages):
        captured["prompt"] = messages[0]["content"]
        return "AI advice", None

    monkeypatch.setattr(ai_features, "_call_chat_completion", fake_call)

    report = ai_features.analyze_spending(_ranking_df())

    assert report.startswith("Verified snapshot:")
    assert "• Top expense categories by amount: Bills" in report
    assert "• Most frequent expense category: Food" in report
    assert "• Account net cash flow: Bank +$300.00" in report
    assert "AI recommendations:\nAI advice" in report

    prompt = captured["prompt"]
    assert "VERIFIED FACTS:" in prompt
    assert "Most frequent expense category: Food" in prompt
    assert "Do not call a category 'largest'" in prompt
    assert "paying off, owing, or clearing account balances" in prompt
    assert "Account net cash flow" not in prompt


def test_analyze_spending_offline_fallback_keeps_snapshot(monkeypatch) -> None:
    monkeypatch.setattr(
        ai_features,
        "_call_chat_completion",
        lambda messages: (None, "API unavailable — using offline analytics."),
    )

    report = ai_features.analyze_spending(_ranking_df())

    assert report.startswith("Note: API unavailable")
    assert "Verified snapshot:" in report
    assert "• Top expense categories by amount: Bills" in report
    assert "Recommendation:" in report
    assert "AI recommendations:" not in report


def test_chat_assistant_offline_queries(monkeypatch) -> None:
    monkeypatch.setattr(ai_features, "_get_api_key", lambda: None)
    df = _sample_df()

    food_reply = ai_features.chat_assistant(df, "How much did I spend on food?")
    assert "Food:" in food_reply
    assert "$541.00" in food_reply

    top_reply = ai_features.chat_assistant(df, "What are my top expenses?")
    assert "Top expense categories" in top_reply

    trend_reply = ai_features.chat_assistant(df, "Show monthly trend")
    assert "2026-01" in trend_reply
    assert "2026-02" in trend_reply


def test_detect_unusual_spending_flags_lone_large_value_with_three_rows() -> None:
    df = pd.DataFrame(
        [
            {"Date": "2026-01-01", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 10.0, "Description": "Coffee"},
            {"Date": "2026-01-02", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 11.0, "Description": "Lunch"},
            {"Date": "2026-01-03", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 1000.0, "Description": "Big dinner"},
        ]
    )
    report = ai_features.detect_unusual_spending(df)
    assert "Unusual Charges" in report
    assert "1,000.00" in report

    normal = df.copy()
    normal.loc[2, "Amount"] = 12.0
    assert "No unusual transaction outliers" in ai_features.detect_unusual_spending(normal)


def test_budget_advice_rounds_to_cents(monkeypatch) -> None:
    df = pd.DataFrame(
        [
            {"Date": "2026-01-01", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 0.1},
            {"Date": "2026-01-02", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 0.2},
        ]
    )
    monkeypatch.setattr(
        ai_features, "_call_chat_completion", lambda messages: (None, None)
    )

    exact = ai_features.budget_advice(df, {"Food": 0.3})
    assert "OVER BUDGET" not in exact
    assert "Near limit (100%)" in exact

    over_df = df.copy()
    over_df.loc[1, "Amount"] = 0.21
    over = ai_features.budget_advice(over_df, {"Food": 0.3})
    assert "OVER BUDGET by $0.01" in over


def test_detect_unusual_spending_flags_outliers_and_duplicates() -> None:
    df = _sample_df()
    # Add extra normal Food transactions so Catering outlier exceeds mean + 2*std
    extra = pd.DataFrame(
        [
            {"Date": "2026-01-06", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 13.0, "Description": "Snack"},
            {"Date": "2026-01-07", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 11.0, "Description": "Bakery"},
            {"Date": "2026-01-08", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 14.0, "Description": "Lunch"},
        ]
    )
    full_df = pd.concat([df, extra], ignore_index=True)
    report = ai_features.detect_unusual_spending(full_df)
    assert "Catering outlier" in report
    assert "Potential Duplicate Charges" in report
    assert "Electric bill" in report


def test_normalize_base_url_allows_https_and_loopback_http() -> None:
    assert (
        ai_features.normalize_base_url(" https://api.example.com/v1/ ")
        == "https://api.example.com/v1"
    )
    assert (
        ai_features.normalize_base_url("http://localhost:11434/v1")
        == "http://localhost:11434/v1"
    )
    assert (
        ai_features.normalize_base_url("http://127.0.0.1:8000")
        == "http://127.0.0.1:8000"
    )
    assert ai_features.normalize_base_url("") == ""


@pytest.mark.parametrize(
    "value",
    [
        "api.example.com/v1",
        "http://api.example.com/v1",
        "ftp://api.example.com",
        "https://",
    ],
)
def test_normalize_base_url_rejects_unsafe_values(value: str) -> None:
    with pytest.raises(ValueError):
        ai_features.normalize_base_url(value)


def test_save_ai_config_validates_and_writes_atomically(
    tmp_path, monkeypatch
) -> None:
    config_path = tmp_path / "ai_config.json"
    monkeypatch.setattr(ai_features, "CONFIG_PATH", str(config_path))

    ai_features.save_ai_config(
        "AIzaTestKey1234567890",
        ai_features.DEFAULT_MODEL,
        "https://api.example.com/v1/",
    )

    payload = json.loads(config_path.read_text(encoding="utf-8"))
    assert payload["base_url"] == "https://api.example.com/v1"
    assert not (tmp_path / "ai_config.json.tmp").exists()

    with pytest.raises(ValueError):
        ai_features.save_ai_config(
            "AIzaTestKey1234567890",
            ai_features.DEFAULT_MODEL,
            "http://api.example.com/v1",
        )
    unchanged = json.loads(config_path.read_text(encoding="utf-8"))
    assert unchanged == payload


def test_load_ai_config_accepts_utf8_bom(tmp_path, monkeypatch) -> None:
    config_path = tmp_path / "ai_config.json"
    config_path.write_bytes(
        b"\xef\xbb\xbf" + json.dumps({"model": ai_features.DEFAULT_MODEL}).encode()
    )
    monkeypatch.setattr(ai_features, "CONFIG_PATH", str(config_path))

    result = ai_features.load_ai_config_with_report()

    assert result.error is None
    assert result.config["model"] == ai_features.DEFAULT_MODEL


@pytest.mark.parametrize("payload", ["[]", "null", '"text"', "42"])
def test_load_ai_config_reports_non_object_json(
    tmp_path, monkeypatch, payload
) -> None:
    config_path = tmp_path / "ai_config.json"
    config_path.write_text(payload, encoding="utf-8")
    monkeypatch.setattr(ai_features, "CONFIG_PATH", str(config_path))

    result = ai_features.load_ai_config_with_report()

    assert result.error
    assert "TypeError" in result.error
    assert result.config == {}


def test_suggest_category_word_boundaries_and_subway(monkeypatch) -> None:
    monkeypatch.setattr(ai_features, "_get_api_key", lambda: None)
    cats = ["Food", "Transport", "Shopping", "Other", "Transfer"]

    assert ai_features.suggest_category("Subway ticket", cats) == "Transport"
    assert ai_features.suggest_category("Subway sandwich", cats) == "Food"
    assert ai_features.suggest_category("Vegas souvenirs", cats) == "Other"


def test_chat_assistant_offline_month_transfers_and_merchant_search(monkeypatch) -> None:
    monkeypatch.setattr(ai_features, "_get_api_key", lambda: None)
    df = pd.concat(
        [
            _sample_df(),
            pd.DataFrame(
                [
                    {
                        "Date": "2026-02-05",
                        "Type": "Transfer",
                        "Category": "Transfer",
                        "Account": "Bank",
                        "Transfer To": "Cash",
                        "Amount": 250.0,
                        "Description": "ATM withdrawal",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    jan_food = ai_features.chat_assistant(df, "How much did I spend on food in 2026-01?")
    assert "[2026-01]" in jan_food
    assert "$541.00" in jan_food

    transfer_reply = ai_features.chat_assistant(df, "Summarize my transfers")
    assert "Transfers: 1 transaction(s), total moved $250.00" in transfer_reply
    assert "Bank → Cash" in transfer_reply

    coffee_reply = ai_features.chat_assistant(df, "How much did I spend on coffee?")
    assert "Matching 'coffee'" in coffee_reply
    assert "$12.00" in coffee_reply


def test_gemini_key_validation_and_model_defaults(
    tmp_path, monkeypatch
) -> None:
    config_path = tmp_path / "ai_config.json"
    config_path.write_text(
        json.dumps({"model": ai_features.DEFAULT_MODEL}), encoding="utf-8"
    )
    monkeypatch.setattr(ai_features, "CONFIG_PATH", str(config_path))
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    monkeypatch.setenv("GEMINI_API_KEY", "sk-invalid-format-key")
    assert ai_features._get_api_key() is None
    assert ai_features.get_ai_status() == (False, "Offline Analytics Engine")

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestGeminiKey123456")
    assert ai_features._get_api_key() == "AIzaTestGeminiKey123456"
    assert ai_features._get_model() == ai_features.DEFAULT_MODEL
    assert ai_features.get_ai_status() == (
        True,
        f"Online ({ai_features.DEFAULT_MODEL})",
    )

    # Missing model in config falls back to default
    config_path.write_text('{"api_key": "AIzaTestKey123456789012"}', encoding="utf-8")
    assert ai_features._get_model() == ai_features.DEFAULT_MODEL


def test_gemini_rest_fallback_formats_payload_and_extracts_text(
    tmp_path, monkeypatch
) -> None:
    config_path = tmp_path / "ai_config.json"
    monkeypatch.setattr(ai_features, "CONFIG_PATH", str(config_path))
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestGeminiKey123456")
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)

    def raise_missing_sdk(*args, **kwargs):
        raise ImportError("google-genai not installed")

    monkeypatch.setattr(ai_features, "_get_client_cached", raise_missing_sdk)

    captured: dict[str, object] = {}

    class _FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps(
                {
                    "candidates": [
                        {"content": {"parts": [{"text": "You spent $12.00 on coffee."}]}}
                    ]
                }
            ).encode("utf-8")

    def fake_urlopen(req, timeout=0):
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResponse()

    monkeypatch.setattr(ai_features.urllib.request, "urlopen", fake_urlopen)

    reply, warning = ai_features._call_chat_completion(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "Coffee?"},
            {"role": "assistant", "content": "Checking..."},
            {"role": "user", "content": "Total?"},
        ]
    )
    assert warning is None
    assert reply == "You spent $12.00 on coffee."
    assert str(captured["url"]).endswith(
        f"/v1beta/models/{ai_features.DEFAULT_MODEL}:generateContent"
    )
    assert captured["headers"]["x-goog-api-key"] == "AIzaTestGeminiKey123456"
    body = captured["body"]
    assert body["systemInstruction"] == {"parts": [{"text": "Be concise."}]}
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]


def _fake_rest_with_errors(
    monkeypatch, tmp_path, errors: dict[str, str]
) -> list[str]:
    config_path = tmp_path / "ai_config.json"
    monkeypatch.setattr(ai_features, "CONFIG_PATH", str(config_path))
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestGeminiKey123456")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)

    def raise_missing_sdk(*args, **kwargs):
        raise ImportError("google-genai not installed")

    monkeypatch.setattr(ai_features, "_get_client_cached", raise_missing_sdk)

    called_models: list[str] = []

    def fake_rest(api_key, base_url, model, system_instruction, turns):
        called_models.append(model)
        if model in errors:
            raise RuntimeError(errors[model])
        return "Fallback response"

    monkeypatch.setattr(ai_features, "_generate_with_rest", fake_rest)
    return called_models


def _all_models() -> list[str]:
    return [ai_features.DEFAULT_MODEL, *ai_features.FALLBACK_MODELS]


def test_gemini_quota_falls_back_to_next_model(tmp_path, monkeypatch) -> None:
    called_models = _fake_rest_with_errors(
        monkeypatch,
        tmp_path,
        {ai_features.DEFAULT_MODEL: "429 RESOURCE_EXHAUSTED: quota exceeded"},
    )

    reply, warning = ai_features._call_chat_completion(
        [{"role": "user", "content": "Coffee?"}]
    )

    assert reply == "Fallback response"
    assert warning is None
    assert called_models == [ai_features.DEFAULT_MODEL, ai_features.FALLBACK_MODELS[0]]


def test_gemini_quota_warning_after_all_models_are_exhausted(
    tmp_path, monkeypatch
) -> None:
    errors = {
        model: "429 RESOURCE_EXHAUSTED: quota exceeded" for model in _all_models()
    }
    called_models = _fake_rest_with_errors(monkeypatch, tmp_path, errors)

    reply, warning = ai_features._call_chat_completion(
        [{"role": "user", "content": "Coffee?"}]
    )

    assert reply is None
    assert warning == "API quota exceeded — switched to offline analytics."
    assert called_models == _all_models()


def test_gemini_transient_error_falls_back_to_next_model(
    tmp_path, monkeypatch
) -> None:
    called_models = _fake_rest_with_errors(
        monkeypatch,
        tmp_path,
        {ai_features.DEFAULT_MODEL: "503 UNAVAILABLE: high demand"},
    )

    reply, warning = ai_features._call_chat_completion(
        [{"role": "user", "content": "Coffee?"}]
    )

    assert reply == "Fallback response"
    assert warning is None
    assert called_models == [ai_features.DEFAULT_MODEL, ai_features.FALLBACK_MODELS[0]]


def test_gemini_transient_warning_after_all_models_fail(
    tmp_path, monkeypatch
) -> None:
    errors = {model: "504 DEADLINE_EXCEEDED" for model in _all_models()}
    called_models = _fake_rest_with_errors(monkeypatch, tmp_path, errors)

    reply, warning = ai_features._call_chat_completion(
        [{"role": "user", "content": "Coffee?"}]
    )

    assert reply is None
    assert warning is not None
    assert warning.startswith("API unavailable (504")
    assert called_models == _all_models()
