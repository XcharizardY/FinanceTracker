"""Headless PyQt6 smoke tests for FinanceApp."""

from __future__ import annotations

import os
import re
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import pandas as pd
from PyQt6.QtCore import QDate
from PyQt6.QtWidgets import QApplication, QLabel, QMessageBox

import ai_features
import main as app_module
from models import AppSettings, SettingsLoadResult


def test_finance_app_smoke(tmp_path, monkeypatch) -> None:
    autosave_file = tmp_path / "autosave.csv"
    settings_file = tmp_path / "settings.json"
    backup_dir = tmp_path / "backups"
    monkeypatch.setattr(app_module, "AUTOSAVE_PATH", str(autosave_file))
    monkeypatch.setattr(app_module, "BACKUP_DIR", str(backup_dir))
    monkeypatch.setattr(
        app_module,
        "load_settings_with_report",
        lambda: SettingsLoadResult(AppSettings(), source_path=str(settings_file)),
    )
    monkeypatch.setattr(app_module, "save_settings", lambda s: None)
    import models

    monkeypatch.setattr(models, "SETTINGS_PATH", str(settings_file))
    monkeypatch.setattr(app_module.FinanceApp, "check_for_updates_async", lambda self: None)

    qt_app = QApplication.instance() or QApplication([])
    assert qt_app is not None

    window = app_module.FinanceApp()
    try:
        assert window.windowTitle() == "Finance Tracker"
        assert not any(
            re.search(r"\bPro\b", label.text())
            for label in window.findChildren(QLabel)
        )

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

        # Manual backups land in the configured folder, not the user profile.
        window.backup_now()
        assert backup_dir.exists()
        assert any(path.suffix == ".csv" for path in backup_dir.iterdir())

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

        # Transfers must not leak the reserved category name into settings.
        window.type_input.setCurrentText("Transfer")
        window.account_input.setCurrentText("Cash")
        window.to_account_input.setCurrentText("Bank")
        window.amount_input.setText("25")
        window.add_transaction()
        assert "Transfer" not in window.categories
        assert len(window.df) == 1
        assert window.df.loc[0, "Transfer To"] == "Bank"
        window.undo_last_change()
        assert len(window.df) == 0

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


def test_stylesheets_do_not_contain_literal_double_braces() -> None:
    import theme

    assert "}}" not in theme.CARD_STYLE
    assert "}}" not in theme.CHAT_LOG_STYLE
    assert "}}" not in theme.build_app_stylesheet()


def test_transaction_dialog_auto_suggestion_runs_off_the_ui_thread(
    monkeypatch,
) -> None:
    import time

    import dialogs

    qt_app = QApplication.instance() or QApplication([])
    assert qt_app is not None
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        lambda *args, **kwargs: QMessageBox.StandardButton.Ok,
    )

    def slow_suggest(description: str, categories: list[str]) -> str:
        time.sleep(0.4)
        return "Food"

    window = dialogs.TransactionDialog(
        None, ["Food", "Other"], ["Cash", "Bank"], suggest_fn=slow_suggest
    )
    window.type_input.setCurrentText("Expense")
    window.desc_input.setText("coffee")

    started = time.monotonic()
    window._apply_suggestion()
    elapsed = time.monotonic() - started
    assert elapsed < 0.25
    assert window.suggest_btn is not None
    assert not window.suggest_btn.isEnabled()
    thread = window._suggest_thread
    assert thread is not None
    assert thread.wait(3000)

    deadline = time.monotonic() + 3.0
    while window._suggest_thread is not None and time.monotonic() < deadline:
        qt_app.processEvents()
        time.sleep(0.01)

    assert window._suggest_thread is None
    assert window.category_input.currentText() == "Food"
    assert window.suggest_btn.isEnabled()
    window.close()


def test_settings_dialog_round_trips_update_preference() -> None:
    import dialogs

    qt_app = QApplication.instance() or QApplication([])
    assert qt_app is not None
    window = dialogs.SettingsDialog(
        None,
        5000.0,
        {"api_key": "", "model": ai_features.DEFAULT_MODEL, "base_url": ""},
        check_updates=False,
    )

    assert not window.check_updates_box.isChecked()
    assert window.values()["check_updates"] is False
    assert window.values()["model"] == ai_features.DEFAULT_MODEL
    window.check_updates_box.setChecked(True)
    assert window.values()["check_updates"] is True
    window.close()

    empty_model_window = dialogs.SettingsDialog(
        None,
        5000.0,
        {"api_key": "", "model": "", "base_url": ""},
    )
    assert empty_model_window.values()["model"] == ai_features.DEFAULT_MODEL
    empty_model_window.close()


def test_settings_dialog_rejects_invalid_base_url(monkeypatch) -> None:
    from PyQt6.QtWidgets import QDialog

    import dialogs

    qt_app = QApplication.instance() or QApplication([])
    assert qt_app is not None
    window = dialogs.SettingsDialog(
        None,
        5000.0,
        {"api_key": "", "model": ai_features.DEFAULT_MODEL, "base_url": ""},
    )
    shown: list[tuple[str, str]] = []
    monkeypatch.setattr(
        dialogs.QMessageBox,
        "warning",
        lambda parent, title, text: shown.append((title, text))
        or QMessageBox.StandardButton.Ok,
    )

    window.base_url_input.setText("api.example.com/v1")
    window.accept()
    assert window.result() != QDialog.DialogCode.Accepted
    assert shown and shown[0][0] == "Invalid Base URL"

    window.base_url_input.setText("https://api.example.com/v1")
    window.accept()
    assert window.result() == QDialog.DialogCode.Accepted


def test_transactions_duplicate_bulk_category_and_copy_report(
    tmp_path, monkeypatch
) -> None:
    autosave_file = tmp_path / "autosave.csv"
    settings_file = tmp_path / "settings.json"
    backup_dir = tmp_path / "backups"
    monkeypatch.setattr(app_module, "AUTOSAVE_PATH", str(autosave_file))
    monkeypatch.setattr(app_module, "BACKUP_DIR", str(backup_dir))
    monkeypatch.setattr(
        app_module,
        "load_settings_with_report",
        lambda: SettingsLoadResult(AppSettings(), source_path=str(settings_file)),
    )
    monkeypatch.setattr(app_module, "save_settings", lambda s: None)
    import models

    monkeypatch.setattr(models, "SETTINGS_PATH", str(settings_file))
    monkeypatch.setattr(app_module.FinanceApp, "check_for_updates_async", lambda self: None)

    qt_app = QApplication.instance() or QApplication([])
    assert qt_app is not None
    window = app_module.FinanceApp()
    try:
        # Formatted currency amount in quick entry works seamlessly
        window.amount_input.setText("$1,200.50")
        window.desc_input.setText("Laptop")
        window.add_transaction()
        assert len(window.df) == 1
        assert float(window.df.loc[0, "Amount"]) == 1200.5

        # Duplicate selected row to today and check multi-select summary
        window._switch_page(1)
        window.table.selectRow(0)
        window.duplicate_selected_transactions()
        assert len(window.df) == 2

        window.table.selectAll()
        assert "Selected:" in window.filtered_summary_label.text()

        # Bulk set category on selected rows
        monkeypatch.setattr(
            app_module.QInputDialog,
            "getItem",
            lambda *args, **kwargs: ("Shopping", True),
        )
        window.bulk_set_category()
        assert list(window.df["Category"]) == ["Shopping", "Shopping"]

        # Copy AI report copies plain text to clipboard
        assert not window.copy_report_btn.isEnabled()
        window._display_ai_report("Test Report", "Line 1\nLine 2")
        assert window.copy_report_btn.isEnabled()
        window._copy_ai_report()
        clipboard = QApplication.clipboard()
        assert clipboard is not None
        assert "Line 1" in clipboard.text()

        # Render 14 months of data cleanly in overview chart
        rows = [
            {
                "Date": f"2025-{month:02d}-05",
                "Type": "Expense",
                "Category": "Food",
                "Account": "Card",
                "Amount": 50.0 + month,
                "Description": "Meal",
            }
            for month in range(1, 13)
        ] + [
            {
                "Date": "2026-01-05",
                "Type": "Expense",
                "Category": "Food",
                "Account": "Card",
                "Amount": 65.0,
                "Description": "Meal",
            },
            {
                "Date": "2026-02-05",
                "Type": "Expense",
                "Category": "Food",
                "Account": "Card",
                "Amount": 70.0,
                "Description": "Meal",
            },
        ]
        window.df = pd.DataFrame(rows)
        window.refresh_all()
        assert len(window.canvas.figure.axes) == 2
    finally:
        window.close()


def test_ai_report_markdown_is_rendered_safely() -> None:
    body = app_module._format_ai_report_body(
        "**Bold** & <tag>\n1. First\n- Item"
    )

    assert "<b>Bold</b>" in body
    assert "&amp;" in body
    assert "&lt;tag&gt;" in body
    assert "<b>1.</b> First" in body
    assert "• Item" in body
