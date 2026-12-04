"""Unit tests for the offline AI and statistical engine."""

from __future__ import annotations

import os
import sys

import pandas as pd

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
