"""Regression tests for loud CSV loading and damaged-file quarantine."""

from __future__ import annotations

import glob
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import pandas as pd
import pytest
from PyQt6.QtWidgets import QApplication, QMessageBox

import main as app_module
import models
from models import (
    AppSettings,
    SettingsLoadResult,
    normalize_dataframe_with_report,
    quarantine_file,
    read_csv_robust,
)


def _valid_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Date": f"2026-01-0{index}",
                "Type": "Expense",
                "Category": "Food",
                "Account": "Cash",
                "Amount": 10.0 + index,
                "Description": f"Row {index}",
            }
            for index in range(1, 4)
        ]
    )


def _write_csv(path, rows: pd.DataFrame) -> None:
    rows.to_csv(path, index=False)


def _build_app(
    monkeypatch,
    tmp_path,
    settings=None,
    settings_result=None,
    ai_config_result=None,
):
    qt_app = QApplication.instance() or QApplication([])
    assert qt_app is not None
    app_settings = settings or AppSettings(check_updates=False)
    if settings_result is None:
        settings_result = SettingsLoadResult(
            app_settings, source_path=str(tmp_path / "settings.json")
        )
    if ai_config_result is None:
        ai_config_result = SimpleNamespace(
            config={}, error=None, source_path=str(tmp_path / "ai_config.json")
        )
    monkeypatch.setattr(app_module, "AUTOSAVE_PATH", str(tmp_path / "autosave.csv"))
    monkeypatch.setattr(
        app_module, "LEGACY_AUTOSAVE_PATH", str(tmp_path / "legacy-autosave.csv")
    )
    monkeypatch.setattr(app_module, "SAMPLE_PATH", str(tmp_path / "sample.csv"))
    monkeypatch.setattr(app_module, "BACKUP_DIR", str(tmp_path / "backups"))
    monkeypatch.setattr(
        app_module, "load_settings_with_report", lambda: settings_result
    )
    monkeypatch.setattr(app_module, "save_settings", lambda settings: None)
    if app_module.ai_features is not None:
        monkeypatch.setattr(
            app_module.ai_features,
            "load_ai_config_with_report",
            lambda: ai_config_result,
        )
        monkeypatch.setattr(
            app_module.ai_features,
            "load_ai_config",
            lambda: {"api_key": "", "model": "gemini-3.6-flash", "base_url": ""},
        )
        monkeypatch.setattr(
            app_module.ai_features,
            "get_ai_status",
            lambda: (False, "Offline Analytics Engine"),
        )
    monkeypatch.setattr(
        app_module.QMessageBox,
        "question",
        lambda *args, **kwargs: QMessageBox.StandardButton.Yes,
    )
    monkeypatch.setattr(
        app_module.QMessageBox,
        "warning",
        lambda *args, **kwargs: QMessageBox.StandardButton.Ok,
    )
    return app_module.FinanceApp()


def test_read_csv_robust_sniffs_semicolon_and_tab_delimiters(tmp_path) -> None:
    semicolon = tmp_path / "semicolon.csv"
    semicolon.write_text(
        "Date;Type;Category;Account;Amount;Description\n"
        "2026-01-01;Expense;Food;Cash;10;Lunch\n",
        encoding="utf-8",
    )
    tabbed = tmp_path / "tabbed.csv"
    tabbed.write_text(
        "Date\tType\tCategory\tAccount\tAmount\tDescription\n"
        "2026-01-02\tExpense\tFood\tCash\t12\tDinner\n",
        encoding="utf-8",
    )

    for path, description in ((semicolon, "Lunch"), (tabbed, "Dinner")):
        raw = read_csv_robust(str(path))
        assert list(raw.columns) == [
            "Date",
            "Type",
            "Category",
            "Account",
            "Amount",
            "Description",
        ]
        assert raw.loc[0, "Description"] == description


def test_semicolon_autosave_loads_through_the_app(tmp_path, monkeypatch) -> None:
    (tmp_path / "autosave.csv").write_text(
        "Date;Type;Category;Account;Amount;Description\n"
        "2026-01-01;Expense;Food;Cash;10;Lunch\n"
        "2026-01-02;Income;Salary;Bank;3000;Pay\n",
        encoding="utf-8",
    )

    window = _build_app(monkeypatch, tmp_path)
    try:
        assert len(window.df) == 2
        assert window.df.loc[1, "Description"] == "Pay"
        assert not window._startup_warnings
    finally:
        window.close()


def test_normalize_report_counts_each_dropped_row_once() -> None:
    raw = pd.DataFrame(
        [
            {"Date": "2026-01-01", "Type": "Expense", "Amount": 10},
            {"Date": "bad", "Type": "Expense", "Amount": 10},
            {"Date": "2026-01-02", "Type": "Expense", "Amount": 0},
            {"Date": "2026-01-03", "Type": "Bogus", "Amount": 10},
            {
                "Date": "2026-01-04",
                "Type": "Transfer",
                "Account": "Cash",
                "Transfer To": "Cash",
                "Amount": 10,
            },
        ]
    )
    normalized, report = normalize_dataframe_with_report(raw)

    assert len(normalized) == 1
    assert report.total_rows == 5
    assert report.loaded_rows == 1
    assert report.dropped_rows == 4
    assert sum(report.reasons.values()) == 4
    assert report.reasons["missing or invalid date"] == 1
    assert report.reasons["amount must be greater than zero"] == 1
    assert report.reasons["unknown transaction type"] == 1
    assert report.reasons["transfer needs a different destination account"] == 1


def test_quarantine_file_moves_or_copies_and_avoids_collisions(tmp_path) -> None:
    original = tmp_path / "autosave.csv"
    original.write_text("original", encoding="utf-8")

    moved = quarantine_file(str(original), label="corrupt", move=True)
    assert moved is not None
    assert not original.exists()
    assert os.path.basename(moved).startswith("autosave.corrupt-")
    with open(moved, encoding="utf-8") as handle:
        assert handle.read() == "original"

    copied_source = tmp_path / "other.csv"
    copied_source.write_text("keep me", encoding="utf-8")
    copied = quarantine_file(str(copied_source), label="partial", move=False)
    assert copied is not None
    assert copied_source.exists()
    with open(copied, encoding="utf-8") as handle:
        assert handle.read() == "keep me"

def test_partial_autosave_keeps_snapshot_and_reports_skipped_rows(
    tmp_path, monkeypatch
) -> None:
    rows = _valid_rows()
    invalid = pd.DataFrame(
        [
            {"Date": "bad", "Type": "Expense", "Amount": 5},
            {"Date": "2026-01-05", "Type": "Expense", "Amount": -1},
        ]
    )
    _write_csv(tmp_path / "autosave.csv", pd.concat([rows, invalid], ignore_index=True))

    window = _build_app(monkeypatch, tmp_path)
    try:
        assert len(window.df) == 3
        snapshots = glob.glob(str(tmp_path / "autosave.partial-*.csv"))
        assert len(snapshots) == 1
        assert (tmp_path / "autosave.csv").exists()
        assert len(window._startup_warnings) == 1
        title, message = window._startup_warnings[0]
        assert title == "Some Transactions Were Skipped"
        assert "Loaded 3 of 5 transactions" in message
        assert "2 row(s) could not be read" in message
        assert "invalid date: 1" in message
        assert "amount must be greater than zero: 1" in message
        assert snapshots[0] in message

        shown: list[tuple[str, str]] = []
        monkeypatch.setattr(
            app_module.QMessageBox,
            "warning",
            lambda parent, heading, text: shown.append((heading, text))
            or QMessageBox.StandardButton.Ok,
        )
        window._show_startup_warnings()
        assert shown == [(title, message)]
    finally:
        window.close()


def test_corrupt_autosave_is_moved_aside_and_next_save_creates_new_file(
    tmp_path, monkeypatch
) -> None:
    corrupt_path = tmp_path / "autosave.csv"
    corrupt_content = "this,is,not\na,valid,ledger\n"
    corrupt_path.write_text(corrupt_content, encoding="utf-8")

    window = _build_app(monkeypatch, tmp_path)
    try:
        assert window.df.empty
        assert not corrupt_path.exists()
        preserved = glob.glob(str(tmp_path / "autosave.corrupt-*.csv"))
        assert len(preserved) == 1
        with open(preserved[0], encoding="utf-8") as handle:
            assert handle.read() == corrupt_content
        assert len(window._startup_warnings) == 1
        title, message = window._startup_warnings[0]
        assert title == "Saved Data Could Not Be Loaded"
        assert preserved[0] in message
        assert "empty ledger" in message
        assert not window._autosave_blocked

        window.amount_input.setText("12.50")
        window.desc_input.setText("After recovery")
        window.add_transaction()
        window.save_now()
        assert corrupt_path.exists()
        assert "After recovery" in corrupt_path.read_text(encoding="utf-8")
        with open(preserved[0], encoding="utf-8") as handle:
            assert handle.read() == corrupt_content
    finally:
        window._startup_warnings.clear()
        window.close()


def test_failed_quarantine_blocks_saving(tmp_path, monkeypatch) -> None:
    corrupt_path = tmp_path / "autosave.csv"
    corrupt_path.write_text("still,not,valid\n", encoding="utf-8")
    monkeypatch.setattr(app_module, "quarantine_file", lambda *args, **kwargs: None)

    window = _build_app(monkeypatch, tmp_path)
    try:
        assert len(window._startup_warnings) == 1
        assert window._autosave_blocked
        assert corrupt_path.exists()
        assert window.autosave() is False
        assert corrupt_path.read_text(encoding="utf-8") == "still,not,valid\n"
    finally:
        window._startup_warnings.clear()
        window.close()


def test_corrupt_settings_are_quarantined_and_reported(tmp_path, monkeypatch) -> None:
    settings_path = tmp_path / "settings.json"
    corrupt_content = '{"categories": ["Food", "Bills"], "savings_goal": '
    settings_path.write_text(corrupt_content, encoding="utf-8")
    result = models.load_settings_with_report(path=str(settings_path))
    assert result.error

    window = _build_app(monkeypatch, tmp_path, settings_result=result)
    try:
        assert not settings_path.exists()
        preserved = glob.glob(str(tmp_path / "settings.corrupt-*.json"))
        assert len(preserved) == 1
        with open(preserved[0], encoding="utf-8") as handle:
            assert handle.read() == corrupt_content
        assert window.settings.savings_goal == AppSettings().savings_goal
        assert not window._settings_write_blocked
        assert len(window._startup_warnings) == 1
        title, message = window._startup_warnings[0]
        assert title == "Saved Settings Could Not Be Loaded"
        assert preserved[0] in message
        assert "default categories" in message

        # Saving now writes a fresh settings file next to the preserved one.
        monkeypatch.setattr(
            app_module,
            "save_settings",
            lambda cfg: models.save_settings(cfg, path=str(settings_path)),
        )
        assert window._persist_settings() is True
        assert settings_path.exists()
        assert models.load_settings(path=str(settings_path)).savings_goal == (
            window.settings.savings_goal
        )
    finally:
        window._startup_warnings.clear()
        window.close()


def test_failed_settings_quarantine_blocks_settings_writes(
    tmp_path, monkeypatch
) -> None:
    settings_path = tmp_path / "settings.json"
    settings_path.write_text("{not valid json", encoding="utf-8")
    result = models.load_settings_with_report(path=str(settings_path))
    assert result.error
    monkeypatch.setattr(app_module, "quarantine_file", lambda *args, **kwargs: None)

    window = _build_app(monkeypatch, tmp_path, settings_result=result)
    saved: list[AppSettings] = []
    monkeypatch.setattr(app_module, "save_settings", saved.append)
    try:
        assert settings_path.exists()
        assert window._settings_write_blocked
        assert len(window._startup_warnings) == 1
        title, message = window._startup_warnings[0]
        assert title == "Saved Settings Could Not Be Loaded"
        assert "could not be moved aside" in message
        assert window._persist_settings(show_message=False) is False
        assert saved == []
        assert settings_path.read_text(encoding="utf-8") == "{not valid json"
    finally:
        window._startup_warnings.clear()
        window.close()


def test_corrupt_ai_config_is_quarantined_and_reported(tmp_path, monkeypatch) -> None:
    import ai_features as ai_module

    ai_path = tmp_path / "ai_config.json"
    corrupt_content = '{"model": "gemini-3.6-flash", "base_url": '
    ai_path.write_text(corrupt_content, encoding="utf-8")
    monkeypatch.setattr(ai_module, "CONFIG_PATH", str(ai_path))
    monkeypatch.setattr(
        ai_module, "LEGACY_AI_CONFIG_PATH", str(tmp_path / "legacy-ai_config.json")
    )
    result = ai_module.load_ai_config_with_report()
    assert result.error

    window = _build_app(monkeypatch, tmp_path, ai_config_result=result)
    try:
        assert not ai_path.exists()
        preserved = glob.glob(str(tmp_path / "ai_config.corrupt-*.json"))
        assert len(preserved) == 1
        with open(preserved[0], encoding="utf-8") as handle:
            assert handle.read() == corrupt_content
        assert not window._ai_config_write_blocked
        assert len(window._startup_warnings) == 1
        title, message = window._startup_warnings[0]
        assert title == "AI Settings Could Not Be Loaded"
        assert preserved[0] in message
        assert "Online AI is off" in message
    finally:
        window._startup_warnings.clear()
        window.close()


def test_failed_ai_config_quarantine_blocks_ai_settings_save(
    tmp_path, monkeypatch
) -> None:
    import ai_features as ai_module

    class FakeSettingsDialog:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def exec(self) -> int:
            return 1

        def values(self) -> dict[str, object]:
            return {
                "savings_goal": 5000.0,
                "check_updates": False,
                "api_key": "AIzaNewKey1234567890",
                "model": "gemini-3.6-flash",
                "base_url": "",
            }

    ai_path = tmp_path / "ai_config.json"
    ai_path.write_text("{not valid json", encoding="utf-8")
    monkeypatch.setattr(ai_module, "CONFIG_PATH", str(ai_path))
    monkeypatch.setattr(
        ai_module, "LEGACY_AI_CONFIG_PATH", str(tmp_path / "legacy-ai_config.json")
    )
    result = ai_module.load_ai_config_with_report()
    assert result.error
    monkeypatch.setattr(app_module, "quarantine_file", lambda *args, **kwargs: None)

    window = _build_app(monkeypatch, tmp_path, ai_config_result=result)
    saved: list[dict[str, object]] = []
    try:
        assert ai_path.exists()
        assert window._ai_config_write_blocked
        assert len(window._startup_warnings) == 1
        title, message = window._startup_warnings[0]
        assert title == "AI Settings Could Not Be Loaded"
        assert "could not be moved aside" in message

        monkeypatch.setattr(app_module, "SettingsDialog", FakeSettingsDialog)
        monkeypatch.setattr(
            app_module.ai_features, "save_ai_config", lambda **kwargs: saved.append(kwargs)
        )
        window.open_settings()

        assert saved == []
        assert ai_path.read_text(encoding="utf-8") == "{not valid json"
        assert "damaged settings file could not be preserved" in (
            window.status_bar.currentMessage()
        )
    finally:
        window._startup_warnings.clear()
        window.close()


def test_app_emits_no_stylesheet_parse_warnings(tmp_path, monkeypatch) -> None:
    from PyQt6.QtCore import qInstallMessageHandler

    messages: list[str] = []
    previous = qInstallMessageHandler(
        lambda mode, context, message: messages.append(message)
    )
    try:
        window = _build_app(monkeypatch, tmp_path)
        window.close()
    finally:
        qInstallMessageHandler(previous)

    stylesheet_problems = [
        message
        for message in messages
        if "stylesheet" in message.lower() or "parse" in message.lower()
    ]
    assert stylesheet_problems == []


def test_chat_requests_are_ignored_while_ai_is_busy(tmp_path, monkeypatch) -> None:
    class BusyThread:
        def isRunning(self) -> bool:
            return True

        def quit(self) -> None:
            return None

        def wait(self, timeout: int) -> bool:
            return True

    window = _build_app(monkeypatch, tmp_path)
    try:
        window.ai_thread = BusyThread()

        window.chat_input.setText("Should not send")
        window.run_ai_chat()
        assert window.chat_input.text() == "Should not send"
        assert window.chat_log.toPlainText() == ""

        window._send_chat_question("Also should not send")
        assert window.chat_log.toPlainText() == ""
        assert window._chat_history == []
    finally:
        window.ai_thread = None
        window.close()


def test_csv_export_writes_utf8_bom_for_excel(tmp_path, monkeypatch) -> None:
    window = _build_app(monkeypatch, tmp_path)
    export_path = tmp_path / "export.csv"
    try:
        window.desc_input.setText("Crème brûlée")
        window.amount_input.setText("9.99")
        window.add_transaction()
        monkeypatch.setattr(
            app_module.QFileDialog,
            "getSaveFileName",
            lambda *args, **kwargs: (str(export_path), "CSV Files (*.csv)"),
        )

        window.save_csv()

        raw = export_path.read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf")
        assert "Crème brûlée" in raw.decode("utf-8-sig")
    finally:
        window._startup_warnings.clear()
        window.close()


def test_update_check_respects_opt_out(tmp_path, monkeypatch) -> None:
    started: list[str] = []

    class FakeThread:
        def __init__(self, *args, **kwargs) -> None:
            started.append(str(kwargs.get("name", "")))

        def start(self) -> None:
            return None

    window = _build_app(monkeypatch, tmp_path)
    try:
        monkeypatch.setattr(app_module.threading, "Thread", FakeThread)

        window.settings.check_updates = False
        window.check_for_updates_async()
        assert started == []

        window.settings.check_updates = True
        window.check_for_updates_async()
        assert started == ["update-check"]
    finally:
        window._startup_warnings.clear()
        window.close()


def test_startup_update_check_is_only_scheduled_when_enabled(
    tmp_path, monkeypatch
) -> None:
    scheduled: list[object] = []

    def record(*args: object) -> None:
        scheduled.append(args[-1])

    monkeypatch.setattr(app_module.QTimer, "singleShot", staticmethod(record))

    disabled = _build_app(monkeypatch, tmp_path)
    try:
        assert disabled.check_for_updates_async not in scheduled
    finally:
        disabled._startup_warnings.clear()
        disabled.close()

    enabled = _build_app(
        monkeypatch, tmp_path, settings=AppSettings(check_updates=True)
    )
    try:
        assert enabled.check_for_updates_async in scheduled
    finally:
        enabled._startup_warnings.clear()
        enabled.close()


def test_settings_save_reports_ai_config_failure(tmp_path, monkeypatch) -> None:
    class FakeSettingsDialog:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def exec(self) -> int:
            return 1

        def values(self) -> dict[str, object]:
            return {
                "savings_goal": 7500.0,
                "check_updates": False,
                "api_key": "AIzaTestKey1234567890",
                "model": "gemini-3.6-flash",
                "base_url": "",
            }

    window = _build_app(monkeypatch, tmp_path)
    shown: list[str] = []

    def fail_save(**kwargs) -> None:
        raise RuntimeError("disk full")

    try:
        monkeypatch.setattr(app_module, "SettingsDialog", FakeSettingsDialog)
        monkeypatch.setattr(app_module.ai_features, "save_ai_config", fail_save)
        monkeypatch.setattr(
            app_module.QMessageBox,
            "warning",
            lambda parent, title, text: shown.append(text)
            or QMessageBox.StandardButton.Ok,
        )

        window.open_settings()

        assert window.savings_goal == 7500.0
        assert window.settings.check_updates is False
        assert shown and "disk full" in shown[0]
        assert "could not be saved" in window.status_bar.currentMessage().lower()
    finally:
        window._startup_warnings.clear()
        window.close()


def test_exception_hook_logs_and_reports_uncaught_errors(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(app_module, "AUTOSAVE_PATH", str(tmp_path / "autosave.csv"))
    shown: list[str] = []
    monkeypatch.setattr(
        app_module.QMessageBox,
        "critical",
        lambda parent, title, text: shown.append(text)
        or QMessageBox.StandardButton.Ok,
    )
    original_hook = sys.excepthook
    try:
        app_module._install_exception_hook()
        try:
            raise ValueError("boom")
        except ValueError:
            sys.excepthook(*sys.exc_info())
    finally:
        sys.excepthook = original_hook

    log_path = tmp_path / "error.log"
    assert log_path.exists()
    assert "ValueError: boom" in log_path.read_text(encoding="utf-8")
    assert shown and "boom" in shown[0]
    assert str(log_path) in shown[0]


def test_never_passes_invalid_config_to_gemini(monkeypatch, tmp_path) -> None:
    import ai_features

    monkeypatch.setattr(ai_features, "CONFIG_PATH", str(tmp_path / "ai_config.json"))
    (tmp_path / "ai_config.json").write_text(
        '{"model": "gemini-3.6-flash", "base_url": "api.example.com/v1"}',
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestKey1234567890")

    assert ai_features._get_api_key() is None
    assert ai_features.get_ai_status() == (False, "Offline (invalid base URL)")
    with pytest.raises(ValueError):
        ai_features.save_ai_config(
            "AIzaTestKey1234567890", "gemini-3.6-flash", "api.example.com/v1"
        )
