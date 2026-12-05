"""Unit tests for data normalization, filtering, analytics, and settings persistence."""

from __future__ import annotations

import os
import sys

import pandas as pd
import pytest

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from models import (
    AppSettings,
    available_months,
    budget_limits_for_month,
    compute_account_balances,
    compute_budget_progress,
    compute_totals,
    filter_transactions,
    format_compact_currency,
    format_currency,
    format_currency_short,
    load_settings,
    merge_transactions,
    normalize_dataframe,
    save_settings,
)


def test_normalize_dataframe_validates_and_cleans_rows() -> None:
    raw = pd.DataFrame(
        [
            {"date": "2026-01-01", "type": "income", "amount": "3000", "category": "Salary", "account": "Bank", "description": "Pay"},
            {"date": "2026-01-02", "type": "Expense", "amount": 25.5, "category": "", "account": "", "description": None},
            {"date": "bad-date", "type": "Expense", "amount": 10},
            {"date": "2026-01-03", "type": "Expense", "amount": -5},
            {"date": "2026-01-04", "type": "Transfer", "amount": 100},
        ]
    )
    norm, dropped = normalize_dataframe(raw, default_account="Cash")
    assert dropped == 3
    assert len(norm) == 2
    assert norm.loc[0, "Type"] == "Income"
    assert norm.loc[1, "Category"] == "Other"
    assert norm.loc[1, "Account"] == "Cash"
    assert norm.loc[1, "Description"] == ""


def test_normalize_dataframe_raises_when_required_columns_missing() -> None:
    raw = pd.DataFrame([{"Date": "2026-01-01", "Amount": 10}])
    with pytest.raises(ValueError, match="Type"):
        normalize_dataframe(raw)


def test_merge_transactions_deduplicates_exact_rows() -> None:
    df1, _ = normalize_dataframe(
        pd.DataFrame(
            [
                {"Date": "2026-01-01", "Type": "Expense", "Category": "Food", "Account": "Cash", "Amount": 12.0, "Description": "Lunch"},
            ]
        )
    )
    df2, _ = normalize_dataframe(
        pd.DataFrame(
            [
                {"Date": "2026-01-01", "Type": "Expense", "Category": "Food", "Account": "Cash", "Amount": 12.0, "Description": "Lunch"},
                {"Date": "2026-01-02", "Type": "Expense", "Category": "Food", "Account": "Cash", "Amount": 15.0, "Description": "Dinner"},
            ]
        )
    )
    merged, added, skipped = merge_transactions(df1, df2, deduplicate=True)
    assert added == 1
    assert skipped == 1
    assert len(merged) == 2


def test_filter_transactions_preserves_original_indices() -> None:
    df, _ = normalize_dataframe(
        pd.DataFrame(
            [
                {"Date": "2026-01-01", "Type": "Income", "Category": "Salary", "Account": "Bank", "Amount": 3000, "Description": "Jan Salary"},
                {"Date": "2026-01-05", "Type": "Expense", "Category": "Food", "Account": "Cash", "Amount": 20, "Description": "Coffee Shop"},
                {"Date": "2026-02-01", "Type": "Expense", "Category": "Bills", "Account": "Bank", "Amount": 100, "Description": "Internet"},
            ]
        )
    )
    filtered = filter_transactions(
        df,
        search="coffee",
        tx_type="Expense",
        category="Food",
        account="Cash",
        date_from=pd.Timestamp("2026-01-01"),
        date_to=pd.Timestamp("2026-01-31"),
    )
    assert list(filtered.index) == [1]


def test_filter_transactions_includes_the_whole_end_date() -> None:
    df, _ = normalize_dataframe(
        pd.DataFrame(
            [
                {"Date": "2026-01-31", "Type": "Expense", "Amount": 10},
                {"Date": "2026-02-01", "Type": "Expense", "Amount": 20},
            ]
        )
    )
    filtered = filter_transactions(
        df,
        date_from=pd.Timestamp("2026-01-01"),
        date_to=pd.Timestamp("2026-01-31"),
    )
    assert len(filtered) == 1
    assert filtered.iloc[0]["Amount"] == 10.0


def test_compute_totals_and_format_currency() -> None:
    df, _ = normalize_dataframe(
        pd.DataFrame(
            [
                {"Date": "2026-01-01", "Type": "Income", "Amount": 1000},
                {"Date": "2026-01-02", "Type": "Expense", "Amount": 250},
            ]
        )
    )
    inc, exp, sav, rate = compute_totals(df)
    assert inc == 1000.0
    assert exp == 250.0
    assert sav == 750.0
    assert rate == pytest.approx(75.0)
    assert format_currency(-42.5) == "-$42.50"


def test_currency_formatters_for_dense_tables() -> None:
    assert format_currency_short(4400) == "$4,400"
    assert format_currency_short(64.3) == "$64.30"
    assert format_currency_short(-1250) == "-$1,250"

    assert format_compact_currency(950) == "$950"
    assert format_compact_currency(1250) == "$1.2k"
    assert format_compact_currency(-2_400_000) == "-$2.4M"
    assert format_compact_currency(float("nan")) == "$0"


def test_compute_budget_progress_and_account_balances() -> None:
    df, _ = normalize_dataframe(
        pd.DataFrame(
            [
                {"Date": "2026-01-01", "Type": "Income", "Category": "Salary", "Account": "Bank", "Amount": 2000},
                {"Date": "2026-01-03", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 600},
                {"Date": "2026-02-03", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 200},
            ]
        )
    )
    assert available_months(df) == ["2026-02", "2026-01"]

    jan_budgets = compute_budget_progress(df, {"Food": 500.0}, month="2026-01")
    assert jan_budgets[0]["status"] == "Over Budget"
    assert jan_budgets[0]["remaining"] == -100.0

    accounts = {item["account"]: item for item in compute_account_balances(df)}
    assert accounts["Bank"]["net"] == 2000.0
    assert accounts["Card"]["net"] == -800.0


def test_budget_limits_for_month_uses_custom_snapshot() -> None:
    settings = AppSettings(
        budgets={"Food": 500.0, "Bills": 1000.0},
        monthly_budgets={"2026-01": {"Food": 650.0}},
    )

    january = budget_limits_for_month(settings, "2026-01")
    assert january == {"Food": 650.0}
    january["Food"] = 1.0
    assert settings.monthly_budgets["2026-01"]["Food"] == 650.0

    assert budget_limits_for_month(settings, "2026-02") == {
        "Food": 500.0,
        "Bills": 1000.0,
    }
    assert budget_limits_for_month(settings, "All Time") == {
        "Food": 500.0,
        "Bills": 1000.0,
    }


def test_settings_round_trip(tmp_path) -> None:
    settings_file = tmp_path / "settings.json"
    cfg = AppSettings(
        categories=["Salary", "Food"],
        accounts=["Cash", "Bank"],
        budgets={"Food": 450.0},
        monthly_budgets={"2026-01": {"Food": 450.0, "Bills": 900.0}},
        savings_goal=12000.0,
    )
    save_settings(cfg, path=str(settings_file))
    loaded = load_settings(path=str(settings_file))
    assert loaded.categories == ["Salary", "Food"]
    assert loaded.accounts == ["Cash", "Bank"]
    assert loaded.budgets == {"Food": 450.0}
    assert loaded.monthly_budgets == {
        "2026-01": {"Food": 450.0, "Bills": 900.0}
    }
    assert loaded.savings_goal == 12000.0


def test_load_settings_keeps_legacy_budgets_as_defaults(tmp_path) -> None:
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"budgets": {"Food": 450.0}}', encoding="utf-8")
    loaded = load_settings(path=str(settings_file))
    assert loaded.budgets == {"Food": 450.0}
    assert loaded.monthly_budgets == {}


def test_load_settings_sanitizes_malformed_values(tmp_path) -> None:
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(
        """
        {
          "categories": [" Food ", "", "Food", 42],
          "accounts": "not-a-list",
          "budgets": {"Food": "abc", "Bills": 120, "Broken": -5},
          "monthly_budgets": {
            "2026-01": {"Food": "abc", "Bills": 250, "Broken": -5},
            "bad": {"Food": 1},
            "2026-13": {"Food": 1},
            "2026-02": "not-a-map"
          },
          "savings_goal": "not-a-number"
        }
        """,
        encoding="utf-8",
    )
    loaded = load_settings(path=str(settings_file))
    assert loaded.categories == ["Food", "42"]
    assert loaded.accounts == ["Cash", "Bank", "Card"]
    assert loaded.budgets == {"Bills": 120.0}
    assert loaded.monthly_budgets == {"2026-01": {"Bills": 250.0}}
    assert loaded.savings_goal == 5000.0
