"""Headless PyQt6 smoke tests for FinanceApp."""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import pandas as pd
from PyQt6.QtCore import QDate
from PyQt6.QtWidgets import QApplication

import main as app_module
from models import AppSettings


def test_finance_app_smoke(tmp_path, monkeypatch) -> None:
    autosave_file = tmp_path / "autosave.csv"
    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(app_module, "AUTOSAVE_PATH", str(autosave_file))
    monkeypatch.setattr(
        app_module, "load_settings", lambda: AppSettings()
    )
    monkeypatch.setattr(
        app_module,
        "save_settings",
        lambda s: app_module.models_save_settings(s)
        if hasattr(app_module, "models_save_settings")
        else None,
    )
    import models

    monkeypatch.setattr(models, "SETTINGS_PATH", str(settings_file))
    monkeypatch.setattr(app_module.FinanceApp, "check_for_updates_async", lambda self: None)

    qt_app = QApplication.instance() or QApplication([])
    assert qt_app is not None

    window = app_module.FinanceApp()
    try:
        # Verify all 4 pages exist and switch cleanly
        assert window.pages.count() == 4
        for idx in range(4):
            window._switch_page(idx)
            assert window.pages.currentIndex() == idx

        # Add a transaction via quick entry form
        window.amount_input.setText("45.50")
        window.desc_input.setText("Grocery run")
        window.add_transaction()
        assert len(window.df) == 1
        assert window.table.rowCount() == 1

        # Force-save writes a readable autosave file
        window.save_now()
        assert autosave_file.exists()
        assert "Grocery run" in autosave_file.read_text(encoding="utf-8")
        assert len(window._shortcuts) == 8

        # Filter table
        window.search_input.setText("grocery")
        assert window.table.rowCount() == 1
        window.search_input.setText("nonexistent")
        assert window.table.rowCount() == 0
        window.reset_filters()
        assert window.table.rowCount() == 1

        # Undo restores empty state and empty-state messaging
        window.undo_last_change()
        assert len(window.df) == 0
        assert not window.overview_empty_banner.isHidden()
        window._switch_page(1)
        assert window.tx_stack.currentWidget() is window.tx_empty
        window._switch_page(0)
        assert window.recent_table.rowCount() == 1
        assert "No transactions yet" in window.recent_table.item(0, 0).text()
        assert window.accounts_table.rowCount() == 1
        assert "No account activity" in window.accounts_table.item(0, 0).text()

        # Ensure charts render with multi-month data without raising
        window.df = pd.DataFrame(
            [
                {"Date": "2026-01-01", "Type": "Income", "Category": "Salary", "Account": "Bank", "Amount": 3000.0, "Description": "Pay"},
                {"Date": "2026-02-05", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 120.0, "Description": "Groceries"},
                {"Date": "2026-03-10", "Type": "Expense", "Category": "Bills", "Account": "Bank", "Amount": 200.0, "Description": "Power"},
            ]
        )
        window.refresh_all()
        assert window.table.rowCount() == 3
        assert window.budget_table.rowCount() >= 2
        # The budget page opens on the current calendar month, never "All Time",
        # while still offering months that contain transactions.
        current_budget_month = window.budget_month_combo.currentText()
        expected_budget_month = max(
            QDate.currentDate().toString("yyyy-MM"), "2026-03"
        )
        assert current_budget_month == expected_budget_month
        assert window.budget_month_combo.findText("2026-03") >= 0

        # Per-month budgets: editing the current month leaves the defaults and
        # other months untouched, and reset restores the defaults.
        window._switch_page(2)
        window.budget_month_combo.setCurrentText(current_budget_month)
        window.update_budgets_view()
        for row in range(window.budget_table.rowCount()):
            if window.budget_table.item(row, 0).text() == "Bills":
                window.budget_table.selectRow(row)
                break
        monkeypatch.setattr(
            app_module.QInputDialog,
            "getDouble",
            lambda *args, **kwargs: (250.0, True),
        )
        window.edit_selected_budget()
        assert window.settings.budgets["Bills"] == 1000.0
        assert (
            window.settings.monthly_budgets[current_budget_month]["Bills"] == 250.0
        )
        assert (
            window.settings.monthly_budgets[current_budget_month]["Food"] == 500.0
        )
        assert window.budget_scope_badge.text() == "Custom"
        assert not window.reset_budget_btn.isHidden()

        window.budget_month_combo.setCurrentText("2026-02")
        window.update_budgets_view()
        assert "2026-02" not in window.settings.monthly_budgets
        assert window.budget_scope_badge.text() == "Defaults"

        window.budget_month_combo.setCurrentText(current_budget_month)
        window.update_budgets_view()
        window.reset_month_budgets()
        assert current_budget_month not in window.settings.monthly_budgets
        assert window.budget_scope_badge.text() == "Defaults"
    finally:
        window.close()
