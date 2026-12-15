"""
Finance Tracker

A desktop personal finance application built with PyQt6, pandas, and matplotlib.
"""

from __future__ import annotations

import html
import json
import os
import re
import sys
import threading
import traceback
import urllib.request
from collections.abc import Callable
from datetime import datetime
from typing import Any, Protocol

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import matplotlib.pyplot as plt
import pandas as pd
import qtawesome as qta
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtCore import QDate, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QCloseEvent,
    QColor,
    QIcon,
    QKeySequence,
    QPixmap,
    QShortcut,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from charts import render_budget_chart, render_overview_charts
from dialogs import (
    LoginDialog,
    ManageItemsDialog,
    OpeningBalancesDialog,
    SecurityDialog,
    SettingsDialog,
    TransactionDialog,
)
from models import (
    AUTOSAVE_PATH,
    BACKUP_DIR,
    COLUMNS,
    LEGACY_AUTOSAVE_PATH,
    LOGO_MARK_PATH,
    LOGO_PATH,
    SAMPLE_PATH,
    TRANSACTION_TYPES,
    TRANSFER_CATEGORY,
    AppSettings,
    SettingsLoadResult,
    available_months,
    budget_limits_for_month,
    compute_account_balances,
    compute_budget_progress,
    compute_totals,
    create_backup_from_dataframe,
    create_daily_backup,
    empty_dataframe,
    ensure_dtypes,
    filter_transactions,
    format_compact_currency,
    format_currency,
    format_currency_short,
    list_backups,
    load_settings_with_report,
    merge_transactions,
    migrate_legacy_autosave,
    normalize_dataframe_with_report,
    parse_amount,
    quarantine_file,
    read_csv_robust,
    referenced_accounts,
    rename_account_references,
    rename_category_references,
    save_settings,
    slice_by_month,
)
from security import (
    ENCRYPTED_HEADER,
    MIN_PASSWORD_LENGTH,
    build_password_config,
    clear_pending_security_config,
    is_lock_enabled,
    kdf_needs_upgrade,
    load_pending_security_config,
    load_security_config,
    pending_security_config_path,
    read_protected_bytes,
    remove_password_config,
    unwrap_key,
    verify_password,
    wrap_key,
    write_pending_security_config,
    write_protected_bytes,
    write_security_config,
)
from theme import (
    BG_CARD,
    BG_ELEVATED,
    BG_SIDEBAR,
    BORDER_SUBTLE,
    BRAND_YELLOW,
    BRAND_YELLOW_BORDER,
    BRAND_YELLOW_HOVER,
    BRAND_YELLOW_PALE,
    BRAND_YELLOW_PRESSED,
    BRAND_YELLOW_TINT,
    BRAND_YELLOW_TINT_STRONG,
    CARD_STYLE,
    CHAT_LOG_STYLE,
    COLOR_EXPENSE,
    COLOR_INCOME,
    COLOR_TRANSFER,
    TEXT_MUTED,
    TEXT_ON_YELLOW,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    build_app_stylesheet,
)

plt.style.use("dark_background")

_ai_features: Any = None
try:
    import ai_features as _ai_features_module
except Exception as exc:  # noqa: BLE001 - optional dependency import  # pragma: no cover
    AI_IMPORT_ERROR: str | None = str(exc)
else:
    _ai_features = _ai_features_module
    AI_IMPORT_ERROR = None


class AiFeatures(Protocol):
    """Interface implemented by the optional AI feature module."""

    CONFIG_PATH: str

    def analyze_spending(self, df: pd.DataFrame) -> str: ...

    def suggest_category(self, description: str, categories: list[str]) -> str | None: ...

    def budget_advice(self, df: pd.DataFrame, budgets: dict[str, float]) -> str: ...

    def chat_assistant(
        self,
        df: pd.DataFrame,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> str: ...

    def detect_unusual_spending(self, df: pd.DataFrame) -> str: ...

    def get_ai_status(self) -> tuple[bool, str]: ...

    def set_session_key(self, cipher_key: bytes | None) -> None: ...

    def load_ai_config(self, cipher_key: bytes | None = None) -> dict[str, str]: ...

    def load_ai_config_with_report(
        self, cipher_key: bytes | None = None
    ) -> Any: ...

    def save_ai_config(
        self,
        api_key: str,
        model: str,
        base_url: str = "",
        cipher_key: bytes | None = None,
    ) -> None: ...


ai_features: AiFeatures | None = _ai_features

APP_VERSION = "1.3.1"
UPDATE_URL = "https://raw.githubusercontent.com/XcharizardY/FinanceTracker/main/data/version.json"
UPDATE_TIMEOUT_SEC = 5

INDEX_ROLE = int(Qt.ItemDataRole.UserRole) + 1

UI_STYLE = build_app_stylesheet()

# Sentinel used by _persist_settings so ``None`` can mean "write plaintext"
# instead of "use the session key".
_USE_SESSION_KEY = object()


def _format_load_reasons(reasons: dict[str, int]) -> str:
    """Render a bullet list of row-drop reasons for a dialog or message."""
    return "\n".join(
        f"• {label}: {count}" for label, count in sorted(reasons.items())
    )


def _format_ai_report_body(text: str) -> str:
    """Render the light Markdown returned by Gemini inside the report HTML."""
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"(?m)^(\d+)\.\s+", r"<b>\1.</b> ", escaped)
    escaped = re.sub(r"(?m)^[-*]\s+", "• ", escaped)
    return escaped.replace("\n", "<br>")


class NumericTableItem(QTableWidgetItem):
    """Table item that sorts numerically while displaying formatted text."""

    def __init__(self, display_text: str, numeric_value: float) -> None:
        super().__init__(display_text)
        self._numeric_value = numeric_value

    def __lt__(self, other: QTableWidgetItem) -> bool:
        if isinstance(other, NumericTableItem):
            return self._numeric_value < other._numeric_value
        return super().__lt__(other)


class AIWorker(QThread):
    """Run a blocking AI request off the GUI thread."""

    finished_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(self, worker_func: Callable[[], str | None]) -> None:
        super().__init__()
        self._worker_func = worker_func

    def run(self) -> None:
        """Execute the worker function and report its result."""
        try:
            result = self._worker_func()
            self.finished_signal.emit(result or "")
        except Exception as exc:  # noqa: BLE001 - errors are surfaced in the UI
            self.error_signal.emit(str(exc))


class FinanceApp(QWidget):
    """Main application window and multi-page transaction workspace."""

    update_available = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Finance Tracker")
        self.setMinimumSize(1080, 700)

        icon_path = LOGO_MARK_PATH if os.path.exists(LOGO_MARK_PATH) else LOGO_PATH
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        self._save_error_shown = False
        self._settings_error_shown = False
        self._initial_window_sized = False
        self._autosave_blocked = False
        self._settings_write_blocked = False
        self._ai_config_write_blocked = False
        self._cipher_key: bytes | None = None
        self._startup_cancelled = False
        self._startup_warnings: list[tuple[str, str]] = []
        self._kdf_upgrade_available = False

        self.setStyleSheet(UI_STYLE)
        if not self._unlock_at_startup():
            self._startup_cancelled = True
            return

        settings_result = (
            load_settings_with_report(cipher_key=self._cipher_key)
            if self._cipher_key is not None
            else load_settings_with_report()
        )
        self.settings: AppSettings = settings_result.settings
        if settings_result.error:
            self._handle_corrupt_settings(settings_result)
        if ai_features is not None:
            self._handle_corrupt_ai_config()

        self.resize(self.settings.window_width, self.settings.window_height)
        self.df = empty_dataframe()
        self._dirty = False
        self._undo_stack: list[pd.DataFrame] = []
        self._chat_history: list[dict[str, str]] = []
        self.ai_thread: AIWorker | None = None

        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(1500)
        self._autosave_timer.timeout.connect(self.autosave)

        self.update_available.connect(self._show_update_available)
        self.init_ui()
        self._install_shortcuts()
        lock_shortcut = QShortcut(QKeySequence("Ctrl+L"), self.pages)
        lock_shortcut.activated.connect(self._handle_lock_shortcut)
        self.setStyleSheet(UI_STYLE)
        self.load_autosave_if_present()
        self._create_startup_backup()
        self.refresh_all()
        self._refresh_ai_status_ui()
        self._refresh_security_ui()
        if self._startup_warnings:
            QTimer.singleShot(0, self._show_startup_warnings)
        if (
            self._kdf_upgrade_available
            and not self.settings.app_lock_upgrade_prompted
        ):
            QTimer.singleShot(0, self._maybe_offer_app_lock_upgrade)
        if self.settings.check_updates:
            QTimer.singleShot(0, self.check_for_updates_async)
        QTimer.singleShot(0, self.amount_input.setFocus)

    def _security_config_path(self) -> str:
        return os.path.join(
            os.path.dirname(os.path.abspath(AUTOSAVE_PATH)), "security.json"
        )

    def _settings_path(self) -> str:
        """Return the settings file beside the active ledger."""
        return os.path.join(
            os.path.dirname(os.path.abspath(AUTOSAVE_PATH)), "settings.json"
        )

    def _file_is_encrypted(self, path: str) -> bool:
        """Return True when a file starts with the encryption header."""
        try:
            with open(path, "rb") as fh:
                return fh.read(len(ENCRYPTED_HEADER)) == ENCRYPTED_HEADER
        except OSError:
            return False

    def _file_readable_with_key(self, path: str, cipher_key: bytes | None) -> bool:
        """Return True when ``path`` can be opened with ``cipher_key``."""
        if not os.path.exists(path):
            return True
        try:
            if os.path.getsize(path) == 0:
                return True
        except OSError:
            return False
        try:
            read_protected_bytes(path, cipher_key)
            return True
        except Exception:  # noqa: BLE001 - wrong key or damaged data
            return False

    def _file_matches_key(self, path: str, cipher_key: bytes | None) -> bool:
        """Return True when a file is already encrypted/plaintext as requested."""
        if not os.path.exists(path):
            return True
        try:
            if os.path.getsize(path) == 0:
                return True
        except OSError:
            return False
        if self._file_is_encrypted(path) != (cipher_key is not None):
            return False
        return self._file_readable_with_key(path, cipher_key)

    def _ledger_readable_with_key(self, cipher_key: bytes | None) -> bool:
        """Return True when the saved ledger can be opened with ``cipher_key``."""
        return self._file_readable_with_key(AUTOSAVE_PATH, cipher_key)

    def _ledger_has_content(self) -> bool:
        """Return True when a non-empty saved ledger exists on disk."""
        try:
            return os.path.exists(AUTOSAVE_PATH) and os.path.getsize(AUTOSAVE_PATH) > 0
        except OSError:
            return False

    def _recovery_files(self) -> list[str]:
        """Return protected files that must be consistent before clearing a journal."""
        paths = [self._settings_path()]
        if ai_features is not None:
            paths.append(ai_features.CONFIG_PATH)
        return paths

    def _write_ledger_with_key(self, cipher_key: bytes | None) -> None:
        """Write the in-memory ledger with an explicit key, raising on failure."""
        csv_bytes = self.df.to_csv(index=False).encode("utf-8")
        write_protected_bytes(AUTOSAVE_PATH, csv_bytes, cipher_key)
        self._dirty = False
        self._save_error_shown = False

    def _rewrite_protected_file(
        self, path: str, old_key: bytes | None, new_key: bytes | None
    ) -> None:
        """Re-encrypt one protected file, accepting one already using ``new_key``."""
        if not os.path.exists(path) or self._file_matches_key(path, new_key):
            return
        try:
            plain = read_protected_bytes(path, old_key)
        except Exception:  # noqa: BLE001 - the transaction may have moved it
            plain = read_protected_bytes(path, new_key)
        write_protected_bytes(path, plain, new_key)

    def _finish_pending_security_change(
        self,
        sec_path: str,
        pending_path: str,
        pending_config: dict[str, Any],
        session_key: bytes | None,
    ) -> bool:
        """Complete an App Lock change that was interrupted before its commit.

        Returns ``True`` when the change is committed. On failure the pending
        journal is kept and startup is aborted so no file is loaded or
        quarantined while it is still protected by the previous key.
        """
        old_key: bytes | None = None
        wrapped = pending_config.get("wrapped_old_key")
        if wrapped and session_key is not None:
            try:
                old_key = unwrap_key(str(wrapped), session_key)
            except Exception:  # noqa: BLE001 - report failed re-encryption below
                old_key = None

        failed: list[str] = []
        try:
            self._rewrite_protected_file(self._settings_path(), old_key, session_key)
        except Exception:  # noqa: BLE001 - collect files that could not be moved
            failed.append(self._settings_path())
        if ai_features is not None:
            try:
                self._rewrite_protected_file(
                    ai_features.CONFIG_PATH, old_key, session_key
                )
            except Exception:  # noqa: BLE001
                failed.append(ai_features.CONFIG_PATH)
        if not failed:
            try:
                # The ledger is normally already on the new key. This covers
                # the case where only another protected file had moved before
                # the crash; the config must not be committed until the ledger
                # is readable with it.
                self._rewrite_protected_file(AUTOSAVE_PATH, old_key, session_key)
            except Exception:  # noqa: BLE001 - keep the journal for retry
                failed.append(AUTOSAVE_PATH)
        if not failed:
            failed.extend(self._rekey_backups(old_key, session_key))

        clean_config = {
            key: value
            for key, value in pending_config.items()
            if key != "wrapped_old_key"
        }
        if not failed:
            try:
                write_security_config(clean_config, sec_path)
            except Exception as exc:  # noqa: BLE001 - keep the journal for retry
                failed.append(sec_path)
                failure_detail = f"\n\nError: {exc}"
            else:
                failure_detail = ""
        else:
            failure_detail = ""

        if failed:
            self._autosave_blocked = True
            names = ", ".join(os.path.basename(path) for path in failed[:6])
            if len(failed) > 6:
                names += f", and {len(failed) - 6} more"
            QMessageBox.critical(
                self,
                "Interrupted Security Change Could Not Finish",
                (
                    "The interrupted App Lock change was not committed because "
                    f"these files could not be switched to the new key: {names}.\n\n"
                    "Your recovery file was kept. Close the app, fix the file "
                    "permissions or move those files, then restart and enter the "
                    "new password again. Nothing was deleted."
                    f"\n\nRecovery file: {pending_path}{failure_detail}"
                ),
            )
            return False

        clear_pending_security_config(sec_path)
        return True

    def _unlock_at_startup(self) -> bool:
        """Prompt for the user's password/PIN when App Lock is enabled."""
        sec_path = self._security_config_path()
        sec_res = load_security_config(sec_path)
        pending_res = load_pending_security_config(sec_path)

        if sec_res.error:
            self._autosave_blocked = True
            self._settings_write_blocked = True
            self._ai_config_write_blocked = True
            QMessageBox.critical(
                self,
                "Security File Error",
                "The security configuration file could not be read. "
                "Data loading and saving are paused to protect your files.\n\n"
                f"File: {sec_res.source_path}\nError: {sec_res.error}",
            )
            return False

        if pending_res.error:
            self._autosave_blocked = True
            self._settings_write_blocked = True
            self._ai_config_write_blocked = True
            QMessageBox.critical(
                self,
                "Interrupted Security Change",
                "A previous App Lock change did not finish, and its recovery "
                "file cannot be read. Data loading and saving are paused to "
                "protect your files.\n\n"
                f"Recovery file: {pending_res.source_path}\n"
                f"Error: {pending_res.error}",
            )
            return False

        if not sec_res.config and not pending_res.config:
            if ai_features is not None:
                ai_features.set_session_key(None)
            return True

        pending_cfg = pending_res.config
        used_pending = {"value": False}
        used_short_password = {"value": False}

        def verify_recovery(password: str) -> tuple[bool, bytes | None]:
            """Accept a password only when it opens the ledger and protected files."""
            active_ok = False
            active_key: bytes | None = None
            active_ledger_ok = False
            active_unreadable: list[str] = []
            if sec_res.config:
                active_ok, active_key = verify_password(password, path=sec_path)
                if active_ok:
                    active_ledger_ok = self._ledger_readable_with_key(active_key)
                    if active_ledger_ok:
                        active_unreadable = [
                            path
                            for path in self._recovery_files()
                            if not self._file_readable_with_key(path, active_key)
                        ]
                        if not active_unreadable:
                            used_pending["value"] = False
                            used_short_password["value"] = (
                                len(password) < MIN_PASSWORD_LENGTH
                            )
                            return True, active_key

            pending_ok = False
            pending_key: bytes | None = None
            if pending_cfg:
                pending_ok, pending_key = verify_password(
                    password, path=pending_res.source_path
                )
                if pending_ok:
                    pending_file_ok = self._ledger_readable_with_key(
                        pending_key
                    ) or any(
                        os.path.exists(path)
                        and self._file_readable_with_key(path, pending_key)
                        for path in self._recovery_files()
                    )
                    if pending_file_ok:
                        used_pending["value"] = True
                        used_short_password["value"] = (
                            len(password) < MIN_PASSWORD_LENGTH
                        )
                        return True, pending_key

            if not (active_ok or pending_ok):
                return False, None

            if active_ok and pending_ok:
                raise ValueError(
                    "That password matches both the previous and new App Lock "
                    "settings, but the ledger could not be opened consistently. "
                    "Restart the app; if this continues, restore a backup."
                )
            if active_ok:
                if not active_ledger_ok:
                    raise ValueError(
                        "That is your previous password, but the ledger was already "
                        "switched to the new password. Enter the new password you "
                        "were setting."
                    )
                names = ", ".join(
                    os.path.basename(path) for path in active_unreadable[:4]
                )
                raise ValueError(
                    "Your previous password opens the ledger, but these protected "
                    f"files could not be opened with it: {names}. They may still use "
                    "the new password. Enter the new password you were setting to "
                    "finish recovery."
                )
            raise ValueError(
                "That is the new password, but no protected file has been switched "
                "to it yet. Enter your previous password."
            )

        subtitle = None
        if pending_cfg:
            subtitle = (
                "An interrupted App Lock change was found. Enter your previous "
                "password first; if it is rejected, enter the new password you "
                "were setting."
            )

        dlg = LoginDialog(
            self,
            verify_fn=verify_recovery,
            cancel_label="Quit",
            subtitle=subtitle,
        )
        if not dlg.exec():
            return False
        self._cipher_key = dlg.cipher_key

        if pending_cfg and used_pending["value"]:
            if not self._finish_pending_security_change(
                sec_path,
                pending_res.source_path,
                pending_cfg,
                dlg.cipher_key,
            ):
                return False
        elif pending_cfg:
            clear_pending_security_config(sec_path)

        self._kdf_upgrade_available = (
            kdf_needs_upgrade(sec_path) or used_short_password["value"]
        )
        if ai_features is not None:
            ai_features.set_session_key(self._cipher_key)
        return True

    # Convenience properties keeping compatibility with existing tests/references
    @property
    def categories(self) -> list[str]:
        return self.settings.categories

    @categories.setter
    def categories(self, value: list[str]) -> None:
        self.settings.categories = value

    @property
    def accounts(self) -> list[str]:
        return self.settings.accounts

    @accounts.setter
    def accounts(self, value: list[str]) -> None:
        self.settings.accounts = value

    @property
    def budgets(self) -> dict[str, float]:
        return self.settings.budgets

    @budgets.setter
    def budgets(self, value: dict[str, float]) -> None:
        self.settings.budgets = value

    @property
    def savings_goal(self) -> float:
        return self.settings.savings_goal

    @savings_goal.setter
    def savings_goal(self, value: float) -> None:
        self.settings.savings_goal = value

    # ------------------------------------------------------------------
    # Persistence & undo
    # ------------------------------------------------------------------

    def _handle_corrupt_settings(self, result: SettingsLoadResult) -> None:
        """Preserve an unreadable settings file before defaults can overwrite it."""
        if not os.path.exists(result.source_path):
            return
        preserved = quarantine_file(result.source_path, label="corrupt", move=True)
        if preserved is None:
            self._settings_write_blocked = True
            message = (
                "The saved settings file could not be read, and it could not be "
                "moved aside. Settings changes are paused so the original is not "
                "overwritten.\n\n"
                f"File: {result.source_path}\nError: {result.error}"
            )
        else:
            message = (
                "The saved settings file could not be read. It was preserved as:\n"
                f"{preserved}\n\n"
                "The app started with default categories, accounts, budgets, and "
                "savings goal. Repair that file or continue with the defaults."
            )
        self._startup_warnings.append(("Saved Settings Could Not Be Loaded", message))

    def _handle_corrupt_ai_config(self) -> None:
        """Preserve an unreadable AI config and keep online AI off."""
        if ai_features is None:
            return
        result = ai_features.load_ai_config_with_report()
        if not result.error or not os.path.exists(result.source_path):
            return
        preserved = quarantine_file(result.source_path, label="corrupt", move=True)
        if preserved is None:
            self._ai_config_write_blocked = True
            message = (
                "The saved AI settings file could not be read, and it could not "
                "be moved aside. AI settings changes are paused so the original "
                "is not overwritten.\n\n"
                f"File: {result.source_path}\nError: {result.error}\n\n"
                "Online AI stays off until the file is repaired or moved."
            )
        else:
            message = (
                "The saved AI settings file could not be read. It was preserved as:\n"
                f"{preserved}\n\n"
                "Online AI is off until you configure it again. The rest of the "
                "app still works offline."
            )
        self._startup_warnings.append(("AI Settings Could Not Be Loaded", message))

    def load_autosave_if_present(self) -> None:
        """Restore the previous session, preserving any unreadable data."""
        migrated = migrate_legacy_autosave(
            AUTOSAVE_PATH, LEGACY_AUTOSAVE_PATH, SAMPLE_PATH
        )
        if migrated:
            self.status_bar.showMessage(
                f"Existing data moved to {AUTOSAVE_PATH}", 10000
            )
        if not os.path.exists(AUTOSAVE_PATH):
            return
        try:
            if os.path.getsize(AUTOSAVE_PATH) == 0:
                return
        except OSError:
            return

        default_acc = self.accounts[0] if self.accounts else "Cash"
        try:
            raw_df = (
                read_csv_robust(AUTOSAVE_PATH, cipher_key=self._cipher_key)
                if self._cipher_key is not None
                else read_csv_robust(AUTOSAVE_PATH)
            )
            normalized, report = normalize_dataframe_with_report(
                raw_df, default_account=default_acc
            )
        except Exception as exc:  # noqa: BLE001 - a bad autosave must not block startup
            quarantine = quarantine_file(AUTOSAVE_PATH, label="corrupt", move=True)
            if quarantine is None:
                self._autosave_blocked = True
                message = (
                    "The saved transactions file could not be read, and it could "
                    "not be moved aside. Saving is paused so the original is not "
                    "overwritten.\n\n"
                    f"File: {AUTOSAVE_PATH}\nError: {exc}"
                )
            else:
                message = (
                    "The saved transactions file could not be read. It was "
                    f"preserved as:\n{quarantine}\n\n"
                    "The app started with an empty ledger. Repair that file or "
                    "restore a backup from Data Tools → Restore Backup."
                )
            self._startup_warnings.append(("Saved Data Could Not Be Loaded", message))
            self.status_bar.showMessage(
                "Saved transactions could not be loaded. See the message for details.",
                12000,
            )
            return

        if report.total_rows == 0:
            return

        if report.dropped_rows == 0:
            self.df = normalized
            self._dirty = False
            self.sync_categories_accounts_from_data()
            if report.warnings:
                self._startup_warnings.append(
                    (
                        "Check Imported Dates and Amounts",
                        "\n\n".join(report.warnings),
                    )
                )
            return

        snapshot = quarantine_file(AUTOSAVE_PATH, label="partial", move=False)
        self.df = normalized
        self._dirty = False
        self.sync_categories_accounts_from_data()
        message = (
            f"Loaded {report.loaded_rows} of {report.total_rows} transactions. "
            f"{report.dropped_rows} row(s) could not be read."
        )
        details = _format_load_reasons(report.reasons)
        if details:
            message += f"\n\nSkipped rows:\n{details}"
        if report.warnings:
            message += "\n\n" + "\n\n".join(report.warnings)
        if snapshot:
            message += (
                "\n\nA copy of the original file was saved as:\n"
                f"{snapshot}"
            )
        else:
            self._autosave_blocked = True
            message += (
                "\n\nThe original file could not be copied, so saving is paused "
                "to protect it."
            )
        self._startup_warnings.append(("Some Transactions Were Skipped", message))
        self.status_bar.showMessage(
            f"Loaded {report.loaded_rows} of {report.total_rows} transactions; "
            f"{report.dropped_rows} row(s) were skipped.",
            12000,
        )

    def _show_startup_warnings(self) -> None:
        """Show queued load warnings after the main window is visible."""
        while self._startup_warnings:
            title, message = self._startup_warnings.pop(0)
            QMessageBox.warning(self, title, message)

    def _maybe_offer_app_lock_upgrade(self) -> None:
        """Offer a one-time password upgrade for older, weaker App Lock settings."""
        if not self._kdf_upgrade_available or self.settings.app_lock_upgrade_prompted:
            return
        answer = QMessageBox.question(
            self,
            "Upgrade App Lock Security",
            "Your App Lock password is shorter than the current "
            f"{MIN_PASSWORD_LENGTH}-character minimum, or it was saved with older, "
            "weaker security settings.\n\n"
            "Change it now to upgrade the password protection used by App Lock. "
            "Your existing password or PIN continues to work until you change it. "
            "If encryption is enabled, changing the password also re-encrypts your "
            "ledger, settings, and backups with the current settings.\n\n"
            "Choose Yes to open Security settings, or No to stop this reminder.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.open_security_settings()
            return
        self.settings.app_lock_upgrade_prompted = True
        self._persist_settings(show_message=False)

    def _create_startup_backup(self) -> None:
        """Keep one automatic snapshot per calendar day."""
        try:
            create_daily_backup(AUTOSAVE_PATH, backup_dir=BACKUP_DIR)
        except OSError:
            pass

    def autosave(self) -> bool:
        """Persist pending changes without interrupting the user."""
        if self._autosave_blocked:
            if not self._save_error_shown:
                self._save_error_shown = True
                self.status_bar.showMessage(
                    "Saving is paused because the previous data file could not be "
                    "preserved. Fix or move it, then restart the app.",
                    12000,
                )
            return False
        if not self._dirty:
            return True
        try:
            csv_bytes = self.df.to_csv(index=False).encode("utf-8")
            write_protected_bytes(AUTOSAVE_PATH, csv_bytes, self._cipher_key)
            self._dirty = False
            self._save_error_shown = False
            return True
        except Exception as exc:  # noqa: BLE001 - saved errors surface in the UI
            if not self._save_error_shown:
                self._save_error_shown = True
                self.status_bar.showMessage(
                    f"Autosave failed: {exc}. Press Ctrl+S or check permissions.",
                    10000,
                )
            return False

    def save_now(self) -> None:
        """Force an immediate autosave and report the result."""
        self._dirty = True
        if self.autosave():
            self.status_bar.showMessage("All changes saved.", 3000)
        else:
            self.status_bar.showMessage(
                "Could not save changes. Check file permissions.", 5000
            )

    def _persist_settings(
        self,
        show_message: bool = True,
        key: Any = _USE_SESSION_KEY,
    ) -> bool:
        if self._settings_write_blocked:
            if show_message and not self._settings_error_shown:
                self._settings_error_shown = True
                self.status_bar.showMessage(
                    "Settings saving is paused because the previous settings "
                    "file could not be preserved. Fix or move it, then restart.",
                    12000,
                )
            return False
        cipher_key = self._cipher_key if key is _USE_SESSION_KEY else key
        try:
            if cipher_key is not None:
                save_settings(self.settings, cipher_key=cipher_key)
            else:
                save_settings(self.settings)
            self._settings_error_shown = False
            return True
        except Exception as exc:  # noqa: BLE001 - report but do not crash
            if show_message and not self._settings_error_shown:
                self._settings_error_shown = True
                self.status_bar.showMessage(
                    f"Could not save settings: {exc}", 8000
                )
            return False

    def _backup_current(self, label: str) -> bool:
        """Create a safety snapshot before a destructive data action."""
        if self.df.empty:
            return True
        try:
            if self._cipher_key is not None:
                create_backup_from_dataframe(
                    self.df,
                    label=label,
                    backup_dir=BACKUP_DIR,
                    cipher_key=self._cipher_key,
                )
            else:
                create_backup_from_dataframe(
                    self.df, label=label, backup_dir=BACKUP_DIR
                )
            return True
        except Exception as exc:  # noqa: BLE001 - caller decides whether to abort
            self.status_bar.showMessage(f"Backup failed: {exc}", 8000)
            return False

    def _push_undo(self) -> None:
        self._undo_stack.append(self.df.copy())
        if len(self._undo_stack) > 15:
            self._undo_stack.pop(0)
        self.undo_btn.setEnabled(bool(self._undo_stack))

    def undo_last_change(self) -> None:
        """Revert the transactions DataFrame to its previous snapshot."""
        if not self._undo_stack:
            return
        self.df = self._undo_stack.pop()
        self.undo_btn.setEnabled(bool(self._undo_stack))
        self._mark_dirty()
        self.refresh_all()
        self.status_bar.showMessage("Reverted last transaction change.", 4000)

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._autosave_timer.start()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _install_shortcuts(self) -> None:
        """Register keyboard shortcuts for common actions."""
        self._shortcuts: list[QShortcut] = []
        for sequence, handler in (
            ("Ctrl+N", self.open_add_transaction_dialog),
            ("Ctrl+F", self.focus_search),
            ("Ctrl+S", self.save_now),
            ("Ctrl+E", self.save_csv),
            ("Ctrl+1", lambda: self._switch_page(0)),
            ("Ctrl+2", lambda: self._switch_page(1)),
            ("Ctrl+3", lambda: self._switch_page(2)),
            ("Ctrl+4", lambda: self._switch_page(3)),
        ):
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.activated.connect(handler)
            self._shortcuts.append(shortcut)

    def focus_search(self) -> None:
        """Jump to the transaction workspace and focus the search box."""
        self._switch_page(1)
        self.search_input.setFocus()
        self.search_input.selectAll()

    def init_ui(self) -> None:
        """Build the multi-page main window layout."""
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        body_layout = QHBoxLayout()
        body_layout.setContentsMargins(0, 0, 0, 0)
        body_layout.setSpacing(0)

        body_layout.addWidget(self.create_sidebar())

        self.pages = QStackedWidget()
        self.pages.addWidget(self._create_overview_page())
        self.pages.addWidget(self._create_transactions_page())
        self.pages.addWidget(self._create_budgets_page())
        self.pages.addWidget(self._create_ai_hub_page())
        body_layout.addWidget(self.pages, stretch=1)

        root_layout.addLayout(body_layout, stretch=1)

        self.status_bar = QStatusBar()
        self.status_bar.showMessage("Ready")
        root_layout.addWidget(self.status_bar)

        self._switch_page(0)

    @staticmethod
    def _make_card_frame() -> QFrame:
        """Create an elevated dark card container with a subtle hairline border."""
        frame = QFrame()
        frame.setObjectName("cardPanel")
        frame.setStyleSheet(CARD_STYLE)
        return frame

    @staticmethod
    def _make_page_header(title: str, subtitle: str) -> QVBoxLayout:
        """Create a consistent two-line title block for workspace pages."""
        header = QVBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(2)
        title_lbl = QLabel(title)
        title_lbl.setStyleSheet(
            f"font-size: 21px; font-weight: 700; color: {TEXT_PRIMARY};"
        )
        sub_lbl = QLabel(subtitle)
        sub_lbl.setStyleSheet(f"font-size: 12px; color: {TEXT_SECONDARY};")
        header.addWidget(title_lbl)
        header.addWidget(sub_lbl)
        return header

    @staticmethod
    def _make_stat_block(parent_layout: QHBoxLayout, caption: str) -> QLabel:
        """Add a compact caption/value stat to a horizontal strip."""
        block = QVBoxLayout()
        block.setSpacing(1)
        caption_lbl = QLabel(caption.upper())
        caption_lbl.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 9.5px; font-weight: 700; "
            "letter-spacing: 0.8px; background: transparent;"
        )
        value_lbl = QLabel("$0.00")
        value_lbl.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-size: 16px; font-weight: 700; "
            "background: transparent;"
        )
        block.addWidget(caption_lbl)
        block.addWidget(value_lbl)
        parent_layout.addLayout(block)
        return value_lbl

    @staticmethod
    def _style_embedded_table(
        table: QTableWidget, row_height: int = 31, font_size: int = 12
    ) -> None:
        """Apply borderless card-embedded styling to a summary table."""
        table.setShowGrid(False)
        table.setAlternatingRowColors(True)
        table.verticalHeader().setVisible(False)
        table.verticalHeader().setDefaultSectionSize(row_height)
        table.setStyleSheet(
            f"QTableWidget {{ background: transparent; border: none; border-radius: 0px; "
            f"font-size: {font_size}px; alternate-background-color: {BG_ELEVATED}; }}"
            f"QTableWidget::item {{ padding: 4px 8px; border-bottom: 1px solid {BORDER_SUBTLE}; }}"
            f"QHeaderView::section {{ background: {BG_ELEVATED}; font-size: 11px; "
            f"padding: 6px 8px; border-radius: 0px; }}"
        )

    def create_sidebar(self) -> QFrame:
        """Create navigation and quick-action sidebar."""
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(224)
        sidebar.setStyleSheet(
            f"""
            QFrame#sidebar {{
                background: {BG_SIDEBAR};
                border-right: 1px solid {BORDER_SUBTLE};
            }}
            QPushButton {{
                background: transparent;
                text-align: left;
                padding: 9px 12px;
                color: {TEXT_SECONDARY};
                font-weight: 500;
                border-radius: 8px;
                border: 1px solid transparent;
            }}
            QPushButton:hover {{
                background: {BG_CARD};
                color: {TEXT_PRIMARY};
            }}
            QPushButton:focus {{
                background: {BG_CARD};
                color: {TEXT_PRIMARY};
                border: 1px solid {BRAND_YELLOW};
            }}
            QPushButton:checked {{
                background: {BRAND_YELLOW_TINT};
                color: {BRAND_YELLOW};
                font-weight: 600;
                border: 1px solid {BRAND_YELLOW_BORDER};
                border-left: 3px solid {BRAND_YELLOW};
            }}
            QPushButton:checked:focus {{
                border: 1px solid {BRAND_YELLOW};
                border-left: 3px solid {BRAND_YELLOW};
            }}
            QPushButton#sidebarPrimary {{
                background: {BRAND_YELLOW};
                color: {TEXT_ON_YELLOW};
                border: 1px solid {BRAND_YELLOW};
                font-weight: 700;
                padding: 10px 12px;
                margin-top: 4px;
            }}
            QPushButton#sidebarPrimary:hover {{
                background: {BRAND_YELLOW_HOVER};
                border-color: {BRAND_YELLOW_HOVER};
            }}
            QPushButton#sidebarPrimary:pressed {{
                background: {BRAND_YELLOW_PRESSED};
                border-color: {BRAND_YELLOW_PRESSED};
            }}
            QPushButton#sidebarPrimary:focus {{
                border: 2px solid {TEXT_ON_YELLOW};
            }}
            QLabel[sectionLabel="true"] {{
                color: {TEXT_MUTED};
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 1.2px;
                padding-left: 8px;
                margin-top: 14px;
                margin-bottom: 2px;
                border: none;
            }}
            """
        )
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(14, 18, 14, 14)
        layout.setSpacing(4)

        header_layout = QHBoxLayout()
        header_layout.setSpacing(10)
        logo = QLabel()
        logo.setStyleSheet("border: none; margin: 0; padding: 0;")
        mark_path = LOGO_MARK_PATH if os.path.exists(LOGO_MARK_PATH) else LOGO_PATH
        if os.path.exists(mark_path):
            logo.setPixmap(
                QPixmap(mark_path).scaled(
                    34,
                    34,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        brand_text = QVBoxLayout()
        brand_text.setSpacing(0)
        title = QLabel(f"Finance <span style='color:{BRAND_YELLOW}'>Tracker</span>")
        title.setTextFormat(Qt.TextFormat.RichText)
        title.setStyleSheet(
            f"font-size: 16px; font-weight: 700; color: {TEXT_PRIMARY}; border: none; margin: 0;"
        )
        subtitle = QLabel("Personal Wealth")
        subtitle.setStyleSheet(
            f"font-size: 10.5px; color: {TEXT_MUTED}; border: none; margin: 0;"
        )
        brand_text.addWidget(title)
        brand_text.addWidget(subtitle)
        header_layout.addWidget(logo)
        header_layout.addLayout(brand_text)
        header_layout.addStretch()
        layout.addLayout(header_layout)
        layout.addSpacing(12)

        workspace_lbl = QLabel("WORKSPACE")
        workspace_lbl.setProperty("sectionLabel", "true")
        layout.addWidget(workspace_lbl)
        self.nav_buttons: list[QPushButton] = []
        self._nav_icon_names: list[str] = []
        nav_specs = [
            ("  Overview", "fa5s.tachometer-alt", 0),
            ("  Transactions", "fa5s.list-alt", 1),
            ("  Budgets", "fa5s.sliders-h", 2),
            ("  AI Hub", "fa5s.robot", 3),
        ]
        for label, icon_name, idx in nav_specs:
            btn = QPushButton(label)
            btn.setIcon(qta.icon(icon_name, color=TEXT_SECONDARY))
            btn.setCheckable(True)
            btn.clicked.connect(lambda _checked, i=idx: self._switch_page(i))
            layout.addWidget(btn)
            self.nav_buttons.append(btn)
            self._nav_icon_names.append(icon_name)

        actions_lbl = QLabel("ACTIONS")
        actions_lbl.setProperty("sectionLabel", "true")
        layout.addWidget(actions_lbl)

        self.sidebar_add_btn = QPushButton("  New Transaction")
        self.sidebar_add_btn.setObjectName("sidebarPrimary")
        self.sidebar_add_btn.setIcon(
            qta.icon("fa5s.plus", color=TEXT_ON_YELLOW)
        )
        self.sidebar_add_btn.setToolTip("Add a transaction (Ctrl+N)")
        self.sidebar_add_btn.clicked.connect(self.open_add_transaction_dialog)
        layout.addWidget(self.sidebar_add_btn)

        data_tools_btn = QPushButton("  Data Tools  ▾")
        data_tools_btn.setIcon(qta.icon("fa5s.database", color=TEXT_SECONDARY))
        data_tools_btn.setToolTip("Import, export, backup, restore, and sample data")
        data_tools_menu = QMenu(data_tools_btn)
        for label, icon_name, handler, separator_before in (
            ("Import CSV", "fa5s.folder-open", self.load_csv, False),
            ("Export CSV", "fa5s.save", self.save_csv, False),
            ("Export Chart", "fa5s.chart-pie", self.export_chart, False),
            ("Backup Now", "fa5s.hdd", self.backup_now, True),
            ("Restore Backup...", "fa5s.history", self.restore_backup, False),
            ("Load Sample Data", "fa5s.file-import", self.load_sample_data, False),
            ("Clear Data", "fa5s.trash-alt", self.clear_all_data, True),
        ):
            if separator_before:
                data_tools_menu.addSeparator()
            action = data_tools_menu.addAction(
                qta.icon(icon_name, color=TEXT_SECONDARY), label
            )
            action.triggered.connect(handler)
        data_tools_btn.setMenu(data_tools_menu)
        layout.addWidget(data_tools_btn)

        settings_btn = QPushButton("  Configure  ▾")
        settings_btn.setIcon(qta.icon("fa5s.cog", color=TEXT_SECONDARY))
        settings_btn.setToolTip(
            "Categories, accounts, opening balances, settings, and security"
        )
        settings_menu = QMenu(settings_btn)
        for label, icon_name, handler in (
            ("Categories", "fa5s.tags", self.manage_categories),
            ("Accounts", "fa5s.wallet", self.manage_accounts),
            ("Opening Balances", "fa5s.coins", self.open_opening_balances),
            ("Settings", "fa5s.sliders-h", self.open_settings),
        ):
            action = settings_menu.addAction(
                qta.icon(icon_name, color=TEXT_SECONDARY), label
            )
            action.triggered.connect(handler)
        settings_menu.addSeparator()
        self.security_action = settings_menu.addAction(
            qta.icon("fa5s.shield-alt", color=TEXT_SECONDARY),
            "Security & App Lock...",
        )
        self.security_action.triggered.connect(self.open_security_settings)
        self.lock_action = settings_menu.addAction(
            qta.icon("fa5s.lock", color=TEXT_SECONDARY), "Lock Now  (Ctrl+L)"
        )
        self.lock_action.triggered.connect(self.lock_app)
        settings_btn.setMenu(settings_menu)
        layout.addWidget(settings_btn)

        layout.addStretch()

        self.sidebar_ai_badge = QLabel("AI: Offline")
        self.sidebar_ai_badge.setStyleSheet(
            f"background: {BG_CARD}; color: {TEXT_SECONDARY}; border: 1px solid {BORDER_SUBTLE}; "
            "border-radius: 8px; padding: 7px 10px; font-size: 11px; "
            "font-weight: 500;"
        )
        self.sidebar_ai_badge.setWordWrap(True)
        layout.addWidget(self.sidebar_ai_badge)

        version_lbl = QLabel(f"Finance Tracker · v{APP_VERSION}")
        version_lbl.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 10.5px; padding-left: 4px; margin-top: 4px; border: none;"
        )
        layout.addWidget(version_lbl)
        return sidebar

    def _switch_page(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        for i, btn in enumerate(self.nav_buttons):
            active = i == index
            btn.setChecked(active)
            if i < len(self._nav_icon_names):
                icon_color = BRAND_YELLOW if active else TEXT_SECONDARY
                btn.setIcon(qta.icon(self._nav_icon_names[i], color=icon_color))

        # Re-render the page's chart after it becomes visible so constrained
        # layout computes against the real widget geometry rather than a hidden stub.
        if index == 0:
            QTimer.singleShot(0, self._refresh_overview_metrics)
        elif index == 2:
            QTimer.singleShot(0, self.update_budgets_view)

        # Keyboard shortcuts can leave focus on a control from the page we just
        # left. Recover it so tabbing continues from the new page.
        focused = QApplication.focusWidget()
        if focused is None or not focused.isVisible():
            targets = {
                0: self.amount_input,
                1: self.search_input,
                2: self.budget_month_combo,
                3: self.chat_input,
            }
            target = targets.get(index)
            if target is not None:
                target.setFocus()

    # ---------------- Page 0: Overview ----------------

    def _create_overview_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 18, 24, 16)
        layout.setSpacing(12)

        # Top header with period filter
        header_row = QHBoxLayout()
        header_row.addLayout(
            self._make_page_header(
                "Financial Overview",
                "Track cash flow, account balances, and savings progress",
            )
        )
        header_row.addStretch()

        period_lbl = QLabel("Period:")
        period_lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        header_row.addWidget(period_lbl)
        self.overview_period_combo = QComboBox()
        self.overview_period_combo.setMinimumWidth(130)
        self.overview_period_combo.addItem("All Time")
        self.overview_period_combo.currentTextChanged.connect(self._refresh_overview_metrics)
        header_row.addWidget(self.overview_period_combo)
        layout.addLayout(header_row)

        # Summary KPI cards: Net Savings is the visual anchor.
        cards_layout = QHBoxLayout()
        cards_layout.setSpacing(12)
        self.savings_card, self.savings_value = self.create_card(
            "Net Savings",
            BRAND_YELLOW,
            text_color=BRAND_YELLOW,
            icon_name="fa5s.piggy-bank",
            icon_bg=BRAND_YELLOW_TINT,
            prominent=True,
        )
        self.income_card, self.income_value = self.create_card(
            "Total Income",
            BRAND_YELLOW,
            icon_name="fa5s.arrow-down",
            icon_bg=BRAND_YELLOW_TINT,
        )
        self.expense_card, self.expense_value = self.create_card(
            "Total Expenses",
            TEXT_PRIMARY,
            icon_name="fa5s.arrow-up",
            icon_bg=BG_ELEVATED,
        )
        self.rate_card, self.rate_value = self.create_card(
            "Savings Rate",
            TEXT_PRIMARY,
            icon_name="fa5s.percentage",
            icon_bg=BG_ELEVATED,
        )
        for card in (self.savings_card, self.income_card, self.expense_card, self.rate_card):
            cards_layout.addWidget(card)
        layout.addLayout(cards_layout)

        # Savings goal bar
        goal_frame = self._make_card_frame()
        goal_layout = QVBoxLayout(goal_frame)
        goal_layout.setContentsMargins(16, 10, 16, 10)
        goal_layout.setSpacing(7)

        goal_header = QHBoxLayout()
        self.goal_label = QLabel()
        self.goal_label.setStyleSheet(
            f"font-weight: 600; color: {TEXT_PRIMARY}; font-size: 12.5px;"
        )
        set_goal_btn = QPushButton(" Set Goal")
        set_goal_btn.setIcon(qta.icon("fa5s.bullseye", color=TEXT_PRIMARY))
        set_goal_btn.setProperty("secondary", "true")
        set_goal_btn.setMinimumWidth(104)
        set_goal_btn.clicked.connect(self.set_savings_goal)
        goal_header.addWidget(self.goal_label)
        goal_header.addStretch()
        goal_header.addWidget(set_goal_btn)
        goal_layout.addLayout(goal_header)

        self.goal_bar = QProgressBar()
        goal_layout.addWidget(self.goal_bar)
        layout.addWidget(goal_frame)

        # Quick add bar
        layout.addWidget(self._create_quick_entry_form())

        self.overview_empty_banner = QLabel(
            "No transactions yet. Add your first one above, or import a CSV from the sidebar."
        )
        self.overview_empty_banner.setWordWrap(True)
        self.overview_empty_banner.setStyleSheet(
            f"background: {BRAND_YELLOW_TINT}; border: 1px solid {BRAND_YELLOW_BORDER}; "
            f"border-left: 3px solid {BRAND_YELLOW}; border-radius: 8px; "
            f"padding: 10px 14px; color: {TEXT_PRIMARY}; font-size: 12.5px;"
        )
        layout.addWidget(self.overview_empty_banner)

        # Split: Charts card on left, Account Summary + Recent Transactions cards on right
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        chart_card = self._make_card_frame()
        chart_layout = QVBoxLayout(chart_card)
        chart_layout.setContentsMargins(10, 10, 10, 10)
        self.canvas = FigureCanvas(Figure(figsize=(6.5, 5.2)))
        chart_layout.addWidget(self.canvas)
        splitter.addWidget(chart_card)

        right_panel = QWidget()
        right_panel.setMinimumWidth(390)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(6, 0, 0, 0)
        right_layout.setSpacing(10)

        acc_card = self._make_card_frame()
        acc_card_layout = QVBoxLayout(acc_card)
        acc_card_layout.setContentsMargins(14, 10, 14, 10)
        acc_card_layout.setSpacing(8)

        acc_header = QHBoxLayout()
        acc_title = QLabel("Account Summary")
        acc_title.setStyleSheet(
            f"font-size: 13.5px; font-weight: 600; color: {TEXT_PRIMARY};"
        )
        acc_header.addWidget(acc_title)
        acc_header.addStretch()
        self.edit_balances_btn = QPushButton(" Balances")
        self.edit_balances_btn.setProperty("secondary", "true")
        self.edit_balances_btn.setIcon(qta.icon("fa5s.edit", color=TEXT_SECONDARY))
        self.edit_balances_btn.setToolTip(
            "Set each account's opening balance before your first recorded transaction."
        )
        self.edit_balances_btn.clicked.connect(self.open_opening_balances)
        acc_header.addWidget(self.edit_balances_btn)
        acc_card_layout.addLayout(acc_header)

        self.accounts_table = QTableWidget()
        self.accounts_table.setColumnCount(4)
        self.accounts_table.setHorizontalHeaderLabels(
            ["Account", "Income", "Expense", "Balance"]
        )
        balance_header = self.accounts_table.horizontalHeaderItem(3)
        if balance_header is not None:
            balance_header.setToolTip(
                "Opening balance plus income, expenses, and transfers through the "
                "selected period end."
            )
        accounts_header = self.accounts_table.horizontalHeader()
        accounts_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in range(1, 4):
            accounts_header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.accounts_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.accounts_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.accounts_table.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.accounts_table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._style_embedded_table(self.accounts_table, row_height=30, font_size=12)
        self.accounts_table.setMinimumHeight(134)
        self.accounts_table.setMaximumHeight(144)
        acc_card_layout.addWidget(self.accounts_table)
        right_layout.addWidget(acc_card)

        recent_card = self._make_card_frame()
        recent_card_layout = QVBoxLayout(recent_card)
        recent_card_layout.setContentsMargins(14, 10, 14, 10)
        recent_card_layout.setSpacing(8)

        recent_header_row = QHBoxLayout()
        recent_title = QLabel("Recent Transactions")
        recent_title.setStyleSheet(
            f"font-size: 13.5px; font-weight: 600; color: {TEXT_PRIMARY};"
        )
        view_all_btn = QPushButton("View All →")
        view_all_btn.setProperty("secondary", "true")
        view_all_btn.clicked.connect(lambda: self._switch_page(1))
        recent_header_row.addWidget(recent_title)
        recent_header_row.addStretch()
        recent_header_row.addWidget(view_all_btn)
        recent_card_layout.addLayout(recent_header_row)

        self.recent_table = QTableWidget()
        self.recent_table.setColumnCount(4)
        self.recent_table.setHorizontalHeaderLabels(["Date", "Category", "Amount", "Details"])
        self._style_embedded_table(self.recent_table, row_height=29, font_size=12)
        recent_header = self.recent_table.horizontalHeader()
        recent_header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        recent_header.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        recent_header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        recent_header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.recent_table.setColumnWidth(1, 118)
        self.recent_table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.recent_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.recent_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.recent_table.setMinimumHeight(96)
        self.recent_table.cellDoubleClicked.connect(self._edit_recent_transaction)
        self.recent_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.recent_table.customContextMenuRequested.connect(
            self._show_recent_context_menu
        )
        recent_card_layout.addWidget(self.recent_table, stretch=1)
        right_layout.addWidget(recent_card, stretch=1)

        splitter.addWidget(right_panel)
        splitter.setSizes([640, 440])
        layout.addWidget(splitter, stretch=1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        return scroll

    def create_card(
        self,
        title: str,
        accent_color: str,
        text_color: str = TEXT_PRIMARY,
        icon_name: str = "fa5s.chart-line",
        icon_bg: str = BG_ELEVATED,
        prominent: bool = False,
    ) -> tuple[QFrame, QLabel]:
        """Create a single dashboard KPI summary card."""
        frame = QFrame()
        frame.setObjectName("kpiCard")
        background = BRAND_YELLOW_TINT if prominent else BG_CARD
        border_color = BRAND_YELLOW_BORDER if prominent else BORDER_SUBTLE
        hover_background = BRAND_YELLOW_TINT_STRONG if prominent else BG_ELEVATED
        value_size = 27 if prominent else 21
        frame.setStyleSheet(
            f"""
            QFrame#kpiCard {{
                background: {background};
                padding: 12px 14px;
                border-radius: 12px;
                border: 1px solid {border_color};
                border-left: 3px solid {accent_color};
            }}
            QFrame#kpiCard:hover {{
                background: {hover_background};
                border-color: {border_color};
                border-left: 3px solid {accent_color};
            }}
            """
        )
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(6)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        label_title = QLabel(title.upper())
        title_color = BRAND_YELLOW if prominent else TEXT_SECONDARY
        label_title.setStyleSheet(
            f"font-size: 11px; color: {title_color}; font-weight: 600; "
            "letter-spacing: 0.7px; border: none;"
        )
        icon_badge = QLabel()
        icon_badge.setFixedSize(26, 26)
        icon_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_badge.setPixmap(qta.icon(icon_name, color=accent_color).pixmap(13, 13))
        icon_badge.setStyleSheet(
            f"background: {icon_bg}; border-radius: 7px; border: none;"
        )
        top_row.addWidget(label_title)
        top_row.addStretch()
        top_row.addWidget(icon_badge)
        layout.addLayout(top_row)

        label_value = QLabel("$0.00")
        label_value.setStyleSheet(
            f"font-size: {value_size}px; font-weight: 700; color: {text_color}; border: none;"
        )
        layout.addWidget(label_value)
        return frame, label_value

    def _create_quick_entry_form(self) -> QFrame:
        """Create the inline quick-add transaction bar."""
        frame = self._make_card_frame()
        layout = QGridLayout(frame)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(8)

        label_style = f"color: {TEXT_SECONDARY}; font-size: 12px; font-weight: 500;"

        self.date_input = QDateEdit()
        self.date_input.setCalendarPopup(True)
        self.date_input.setDisplayFormat("yyyy-MM-dd")
        self.date_input.setDate(QDate.currentDate())
        self.date_input.setMinimumWidth(134)

        self.type_input = QComboBox()
        self.type_input.addItems(list(TRANSACTION_TYPES))

        self.category_input = QComboBox()
        self.category_input.addItems(self.categories)

        self.to_account_input = QComboBox()
        self.to_account_input.addItems(self.accounts)

        self.quick_category_label = QLabel("Category")
        self.quick_category_label.setStyleSheet(label_style)
        self.quick_category_field = QStackedWidget()
        self.quick_category_field.addWidget(self.category_input)
        self.quick_category_field.addWidget(self.to_account_input)

        self.account_input = QComboBox()
        self.account_input.addItems(self.accounts)

        self.amount_input = QLineEdit()
        self.amount_input.setPlaceholderText("0.00")
        self.amount_input.returnPressed.connect(self.add_transaction)

        self.desc_input = QLineEdit()
        self.desc_input.setPlaceholderText("Notes (optional)")
        self.desc_input.returnPressed.connect(self.add_transaction)

        for row_idx, (text, widget) in enumerate(
            (("Date", self.date_input), ("Account", self.account_input))
        ):
            lbl = QLabel(text)
            lbl.setStyleSheet(label_style)
            layout.addWidget(lbl, row_idx, 0)
            layout.addWidget(widget, row_idx, 1)

        for row_idx, (text, widget) in enumerate(
            (("Type", self.type_input), ("Amount", self.amount_input))
        ):
            lbl = QLabel(text)
            lbl.setStyleSheet(label_style)
            layout.addWidget(lbl, row_idx, 2)
            layout.addWidget(widget, row_idx, 3)

        layout.addWidget(self.quick_category_label, 0, 4)
        layout.addWidget(self.quick_category_field, 0, 5)
        desc_lbl = QLabel("Description")
        desc_lbl.setStyleSheet(label_style)
        layout.addWidget(desc_lbl, 1, 4)
        layout.addWidget(self.desc_input, 1, 5)

        self.ai_category_btn = QPushButton(" Auto-Tag")
        self.ai_category_btn.setProperty("aiAccent", "true")
        self.ai_category_btn.setIcon(qta.icon("fa5s.magic", color=BRAND_YELLOW))
        self.ai_category_btn.setToolTip("Suggest a category from the description.")
        self.ai_category_btn.setMinimumWidth(148)
        self.ai_category_btn.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.ai_category_btn.clicked.connect(self.run_ai_category)

        add_btn = QPushButton(" Add Entry")
        add_btn.setIcon(qta.icon("fa5s.plus-circle", color=TEXT_ON_YELLOW))
        add_btn.setToolTip("Add transaction (or press Enter in Amount or Description).")
        add_btn.setMinimumWidth(148)
        add_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        add_btn.clicked.connect(self.add_transaction)

        # Keep the primary actions beside the fields so the form stays compact
        # enough to leave room for the dashboard tables at the minimum height.
        btn_column = QVBoxLayout()
        btn_column.setSpacing(8)
        btn_column.addWidget(self.ai_category_btn)
        btn_column.addWidget(add_btn)
        layout.addLayout(btn_column, 0, 6, 2, 1)
        layout.setColumnStretch(1, 1)
        layout.setColumnStretch(3, 1)
        layout.setColumnStretch(5, 2)

        self.type_input.currentTextChanged.connect(self._on_quick_type_changed)
        self.account_input.currentTextChanged.connect(self._ensure_distinct_quick_accounts)
        self._on_quick_type_changed()
        return frame

    def _on_quick_type_changed(self) -> None:
        """Swap the category field for a destination account on transfers."""
        is_transfer = self.type_input.currentText() == TRANSFER_CATEGORY
        self.quick_category_field.setCurrentWidget(
            self.to_account_input if is_transfer else self.category_input
        )
        self.quick_category_label.setText("To account" if is_transfer else "Category")
        self.ai_category_btn.setVisible(not is_transfer)
        if is_transfer:
            self._ensure_distinct_quick_accounts()

    def _ensure_distinct_quick_accounts(self) -> None:
        """Keep the quick-add transfer destination away from its source."""
        if self.type_input.currentText() != TRANSFER_CATEGORY:
            return
        if self.to_account_input.count() < 2:
            return
        if self.to_account_input.currentText() != self.account_input.currentText():
            return
        next_index = (self.account_input.currentIndex() + 1) % self.to_account_input.count()
        self.to_account_input.setCurrentIndex(next_index)

    # ---------------- Page 1: Transactions ----------------

    def _create_transactions_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 18, 24, 16)
        layout.setSpacing(12)

        top_row = QHBoxLayout()
        top_row.addLayout(
            self._make_page_header(
                "Transactions",
                "Search, filter, and manage transactions",
            )
        )
        top_row.addStretch()

        add_btn = QPushButton(" Add")
        add_btn.setIcon(qta.icon("fa5s.plus", color=TEXT_ON_YELLOW))
        add_btn.clicked.connect(self.open_add_transaction_dialog)

        self.edit_tx_btn = QPushButton(" Edit")
        self.edit_tx_btn.setProperty("secondary", "true")
        self.edit_tx_btn.setIcon(qta.icon("fa5s.edit", color=TEXT_PRIMARY))
        self.edit_tx_btn.setEnabled(False)
        self.edit_tx_btn.clicked.connect(self.edit_selected_transaction)

        self.delete_tx_btn = QPushButton(" Delete")
        self.delete_tx_btn.setProperty("danger", "true")
        self.delete_tx_btn.setIcon(qta.icon("fa5s.trash", color=TEXT_SECONDARY))
        self.delete_tx_btn.setEnabled(False)
        self.delete_tx_btn.clicked.connect(self.delete_selected_transactions)

        self.undo_btn = QPushButton(" Undo")
        self.undo_btn.setProperty("secondary", "true")
        self.undo_btn.setIcon(qta.icon("fa5s.undo", color=TEXT_PRIMARY))
        self.undo_btn.setEnabled(False)
        self.undo_btn.clicked.connect(self.undo_last_change)

        for btn in (add_btn, self.edit_tx_btn, self.delete_tx_btn, self.undo_btn):
            top_row.addWidget(btn)
        layout.addLayout(top_row)

        # Filter bar: search always visible, advanced filters on demand.
        filter_frame = self._make_card_frame()
        filter_outer = QVBoxLayout(filter_frame)
        filter_outer.setContentsMargins(16, 12, 16, 12)
        filter_outer.setSpacing(10)

        search_row = QHBoxLayout()
        search_row.setSpacing(8)
        filter_lbl_style = f"color: {TEXT_SECONDARY}; font-size: 12px; font-weight: 500;"

        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search description, category, account...")
        self.search_input.setMinimumWidth(200)
        self.search_input.addAction(
            qta.icon("fa5s.search", color=TEXT_MUTED),
            QLineEdit.ActionPosition.LeadingPosition,
        )
        self.search_input.textChanged.connect(self.update_table)
        search_row.addWidget(self.search_input, stretch=1)

        self.filters_toggle = QPushButton(" Filters")
        self.filters_toggle.setIcon(qta.icon("fa5s.filter", color=TEXT_SECONDARY))
        self.filters_toggle.setProperty("secondary", "true")
        self.filters_toggle.setCheckable(True)
        self.filters_toggle.setToolTip("Show or hide advanced filters.")
        search_row.addWidget(self.filters_toggle)

        reset_btn = QPushButton(" Reset")
        reset_btn.setIcon(qta.icon("fa5s.redo-alt", color=TEXT_SECONDARY))
        reset_btn.setProperty("secondary", "true")
        reset_btn.setMinimumWidth(92)
        reset_btn.setToolTip("Clear search text and all active filters.")
        reset_btn.clicked.connect(self.reset_filters)
        search_row.addWidget(reset_btn)
        filter_outer.addLayout(search_row)

        self.advanced_filters = QWidget()
        advanced_layout = QGridLayout(self.advanced_filters)
        advanced_layout.setContentsMargins(0, 0, 0, 0)
        advanced_layout.setHorizontalSpacing(10)
        advanced_layout.setVerticalSpacing(8)

        self.filter_type_combo = QComboBox()
        self.filter_type_combo.addItems(["All", *TRANSACTION_TYPES])
        self.filter_type_combo.currentTextChanged.connect(self.update_table)

        self.filter_cat_combo = QComboBox()
        self.filter_cat_combo.addItem("All")
        self.filter_cat_combo.currentTextChanged.connect(self.update_table)

        self.filter_acc_combo = QComboBox()
        self.filter_acc_combo.addItem("All")
        self.filter_acc_combo.currentTextChanged.connect(self.update_table)

        self.date_filter_chk = QCheckBox("Date range:")
        self.date_filter_chk.toggled.connect(self._toggle_date_filters)

        self.filter_from_date = QDateEdit()
        self.filter_from_date.setCalendarPopup(True)
        self.filter_from_date.setDisplayFormat("yyyy-MM-dd")
        self.filter_from_date.setDate(QDate.currentDate().addMonths(-1))
        self.filter_from_date.setEnabled(False)
        self.filter_from_date.dateChanged.connect(self.update_table)

        self.filter_to_date = QDateEdit()
        self.filter_to_date.setCalendarPopup(True)
        self.filter_to_date.setDisplayFormat("yyyy-MM-dd")
        self.filter_to_date.setDate(QDate.currentDate())
        self.filter_to_date.setEnabled(False)
        self.filter_to_date.dateChanged.connect(self.update_table)

        self.filter_to_label = QLabel("to")
        self.filter_to_label.setStyleSheet(filter_lbl_style)
        self.filter_to_label.setVisible(False)
        self.filter_from_date.setVisible(False)
        self.filter_to_date.setVisible(False)

        for col_idx, text, widget in (
            (0, "Type:", self.filter_type_combo),
            (2, "Category:", self.filter_cat_combo),
            (4, "Account:", self.filter_acc_combo),
        ):
            lbl = QLabel(text)
            lbl.setStyleSheet(filter_lbl_style)
            advanced_layout.addWidget(lbl, 0, col_idx)
            advanced_layout.addWidget(widget, 0, col_idx + 1)
        advanced_layout.addWidget(self.date_filter_chk, 1, 0)
        advanced_layout.addWidget(self.filter_from_date, 1, 1)
        advanced_layout.addWidget(self.filter_to_label, 1, 2)
        advanced_layout.addWidget(self.filter_to_date, 1, 3)
        advanced_layout.setColumnStretch(1, 1)
        advanced_layout.setColumnStretch(3, 1)
        advanced_layout.setColumnStretch(5, 1)
        self.advanced_filters.setVisible(False)
        self.filters_toggle.toggled.connect(self.advanced_filters.setVisible)
        filter_outer.addWidget(self.advanced_filters)
        layout.addWidget(filter_frame)

        self.filtered_summary_label = QLabel()
        self.filtered_summary_label.setTextFormat(Qt.TextFormat.RichText)
        self.filtered_summary_label.setWordWrap(True)
        self.filtered_summary_label.setStyleSheet(
            f"background: {BG_CARD}; border: 1px solid {BORDER_SUBTLE}; border-radius: 8px; "
            f"padding: 8px 14px; color: {TEXT_SECONDARY}; font-size: 12px;"
        )
        layout.addWidget(self.filtered_summary_label)

        self.tx_stack = QStackedWidget()

        self.table = QTableWidget()
        self.table.setColumnCount(len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        table_header = self.table.horizontalHeader()
        for column in (0, 1, 5):
            table_header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        for column, width in ((2, 128), (3, 82), (4, 102)):
            table_header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
            self.table.setColumnWidth(column, width)
        table_header.setSectionResizeMode(
            len(COLUMNS) - 1, QHeaderView.ResizeMode.Stretch
        )
        self.table.setShowGrid(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(35)
        self.table.itemSelectionChanged.connect(self._update_tx_selection_actions)
        self.table.cellDoubleClicked.connect(lambda _r, _c: self.edit_selected_transaction())
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(
            self._show_transactions_context_menu
        )
        self.tx_stack.addWidget(self.table)

        self.tx_empty = self._make_card_frame()
        empty_layout = QVBoxLayout(self.tx_empty)
        empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_layout.setSpacing(12)
        empty_icon = QLabel()
        empty_icon.setFixedSize(64, 64)
        empty_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_icon.setPixmap(qta.icon("fa5s.list", color=BRAND_YELLOW).pixmap(28, 28))
        empty_icon.setStyleSheet(
            f"background: {BRAND_YELLOW_TINT}; border: 1px solid {BRAND_YELLOW_BORDER}; "
            "border-radius: 32px;"
        )
        empty_layout.addWidget(empty_icon, alignment=Qt.AlignmentFlag.AlignCenter)
        self.tx_empty_title = QLabel("No transactions yet")
        self.tx_empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.tx_empty_title.setStyleSheet(
            f"font-size: 16px; font-weight: 700; color: {TEXT_PRIMARY};"
        )
        empty_layout.addWidget(self.tx_empty_title)
        self.tx_empty_hint = QLabel(
            "Add your first transaction or import a CSV to get started."
        )
        self.tx_empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.tx_empty_hint.setWordWrap(True)
        self.tx_empty_hint.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12.5px;")
        empty_layout.addWidget(self.tx_empty_hint)
        self.tx_stack.addWidget(self.tx_empty)

        layout.addWidget(self.tx_stack, stretch=1)

        del_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.table)
        del_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        del_shortcut.activated.connect(self.delete_selected_transactions)
        undo_shortcut = QShortcut(QKeySequence.StandardKey.Undo, self.table)
        undo_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        undo_shortcut.activated.connect(self.undo_last_change)
        return page

    def _toggle_date_filters(self, enabled: bool) -> None:
        self.filter_from_date.setEnabled(enabled)
        self.filter_to_date.setEnabled(enabled)
        self.filter_from_date.setVisible(enabled)
        self.filter_to_date.setVisible(enabled)
        self.filter_to_label.setVisible(enabled)
        self.update_table()

    def _update_filter_toggle_label(self) -> None:
        """Indicate how many advanced filters are narrowing the table."""
        active = 0
        if self.filter_type_combo.currentText() != "All":
            active += 1
        if self.filter_cat_combo.currentText() != "All":
            active += 1
        if self.filter_acc_combo.currentText() != "All":
            active += 1
        if self.date_filter_chk.isChecked():
            active += 1
        self.filters_toggle.setText(f" Filters ({active})" if active else " Filters")

    def reset_filters(self) -> None:
        """Reset all transaction table filters."""
        self.search_input.blockSignals(True)
        self.filter_type_combo.blockSignals(True)
        self.filter_cat_combo.blockSignals(True)
        self.filter_acc_combo.blockSignals(True)
        self.date_filter_chk.blockSignals(True)
        try:
            self.search_input.clear()
            self.filter_type_combo.setCurrentIndex(0)
            self.filter_cat_combo.setCurrentIndex(0)
            self.filter_acc_combo.setCurrentIndex(0)
            self.date_filter_chk.setChecked(False)
            self.filter_from_date.setEnabled(False)
            self.filter_to_date.setEnabled(False)
            self.filter_from_date.setVisible(False)
            self.filter_to_date.setVisible(False)
            self.filter_to_label.setVisible(False)
        finally:
            self.search_input.blockSignals(False)
            self.filter_type_combo.blockSignals(False)
            self.filter_cat_combo.blockSignals(False)
            self.filter_acc_combo.blockSignals(False)
            self.date_filter_chk.blockSignals(False)
        self.update_table()

    # ---------------- Page 2: Budgets ----------------

    def _create_budgets_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 18, 24, 16)
        layout.setSpacing(14)

        top_row = QHBoxLayout()
        top_row.addLayout(
            self._make_page_header(
                "Category Budgets",
                "Monthly limits and spending progress",
            )
        )
        top_row.addStretch()

        month_lbl = QLabel("Month:")
        month_lbl.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        top_row.addWidget(month_lbl)
        self.budget_month_combo = QComboBox()
        self.budget_month_combo.setMinimumWidth(112)
        self.budget_month_combo.addItem("All Time")
        self.budget_month_combo.setToolTip(
            "Budgets are saved per month. Months without custom limits use your defaults."
        )
        self.budget_month_combo.currentTextChanged.connect(self.update_budgets_view)
        top_row.addWidget(self.budget_month_combo)

        self.budget_scope_badge = QLabel("Defaults")
        self.budget_scope_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.budget_scope_badge.setMinimumWidth(78)
        self.budget_scope_badge.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self.budget_scope_badge.setStyleSheet(
            f"color: {TEXT_SECONDARY}; font-size: 11px; font-weight: 600; "
            f"background: {BG_CARD}; padding: 4px 10px; border: 1px solid {BORDER_SUBTLE}; "
            "border-radius: 10px;"
        )
        top_row.addWidget(self.budget_scope_badge)

        self.reset_budget_btn = QPushButton(" Use Defaults")
        self.reset_budget_btn.setProperty("secondary", "true")
        self.reset_budget_btn.setIcon(qta.icon("fa5s.undo", color=TEXT_PRIMARY))
        self.reset_budget_btn.setToolTip(
            "Remove this month's custom limits and use your default budgets."
        )
        self.reset_budget_btn.clicked.connect(self.reset_month_budgets)
        self.reset_budget_btn.setVisible(False)
        top_row.addWidget(self.reset_budget_btn)

        set_budget_btn = QPushButton(" Edit Limit")
        set_budget_btn.setIcon(qta.icon("fa5s.edit", color=TEXT_ON_YELLOW))
        set_budget_btn.setToolTip(
            "Set the selected category's limit for the chosen month."
        )
        set_budget_btn.clicked.connect(self.edit_selected_budget)
        top_row.addWidget(set_budget_btn)
        layout.addLayout(top_row)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        budget_card = self._make_card_frame()
        budget_card_layout = QVBoxLayout(budget_card)
        budget_card_layout.setContentsMargins(14, 12, 14, 12)
        budget_card_layout.setSpacing(10)

        summary_row = QHBoxLayout()
        summary_row.setSpacing(26)
        self.budget_total_value = self._make_stat_block(summary_row, "Total limit")
        self.budget_spent_value = self._make_stat_block(summary_row, "Spent")
        self.budget_remaining_value = self._make_stat_block(summary_row, "Remaining")
        summary_row.addStretch()
        budget_card_layout.addLayout(summary_row)

        self.budget_table = QTableWidget()
        self.budget_table.setColumnCount(6)
        self.budget_table.setHorizontalHeaderLabels(
            ["Category", "Spent", "Limit", "Remaining", "Used %", "Status"]
        )
        budget_header = self.budget_table.horizontalHeader()
        budget_header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column, width in ((1, 58), (2, 58), (3, 74), (4, 54), (5, 70)):
            budget_header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
            self.budget_table.setColumnWidth(column, width)
        self.budget_table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.budget_table.setShowGrid(False)
        self.budget_table.setAlternatingRowColors(True)
        self._style_embedded_table(self.budget_table, row_height=34, font_size=12)
        self.budget_table.setMinimumWidth(430)
        self.budget_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.budget_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.budget_table.verticalHeader().setVisible(False)
        self.budget_table.verticalHeader().setDefaultSectionSize(34)
        self.budget_table.cellDoubleClicked.connect(lambda _r, _c: self.edit_selected_budget())
        self.budget_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.budget_table.customContextMenuRequested.connect(
            self._show_budget_context_menu
        )
        budget_card_layout.addWidget(self.budget_table, stretch=1)
        splitter.addWidget(budget_card)

        budget_chart_card = self._make_card_frame()
        budget_chart_layout = QVBoxLayout(budget_chart_card)
        budget_chart_layout.setContentsMargins(10, 10, 10, 10)
        self.budget_canvas = FigureCanvas(Figure(figsize=(5.5, 4.5)))
        budget_chart_layout.addWidget(self.budget_canvas)
        splitter.addWidget(budget_chart_card)
        splitter.setSizes([610, 450])
        layout.addWidget(splitter, stretch=1)
        return page

    # ---------------- Page 3: AI Hub ----------------

    def _create_ai_hub_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(24, 18, 24, 16)
        layout.setSpacing(14)

        top_row = QHBoxLayout()
        top_row.addLayout(
            self._make_page_header(
                "AI Assistant Hub",
                "Insights, budget advice, and anomaly checks",
            )
        )
        top_row.addStretch()

        self.ai_status_label = QLabel()
        self.ai_status_label.setStyleSheet(
            f"background: {BG_CARD}; border: 1px solid {BORDER_SUBTLE}; border-radius: 8px; "
            f"padding: 6px 12px; font-size: 12px; color: {TEXT_SECONDARY};"
        )
        top_row.addWidget(self.ai_status_label)

        config_ai_btn = QPushButton(" Configure AI")
        config_ai_btn.setProperty("secondary", "true")
        config_ai_btn.setIcon(qta.icon("fa5s.key", color=TEXT_PRIMARY))
        config_ai_btn.clicked.connect(self.open_settings)
        top_row.addWidget(config_ai_btn)
        layout.addLayout(top_row)

        self.ai_loading_bar = QProgressBar()
        self.ai_loading_bar.setRange(0, 0)
        self.ai_loading_bar.setVisible(False)
        layout.addWidget(self.ai_loading_bar)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left: One-click reports
        left_widget = QWidget()
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(0, 0, 6, 0)
        left_layout.setSpacing(10)

        self.ai_insights_btn = QPushButton("  Financial Insights")
        self.ai_insights_btn.setIcon(qta.icon("fa5s.lightbulb", color=BRAND_YELLOW))
        self.ai_insights_btn.setProperty("report", "true")
        self.ai_insights_btn.setToolTip("Summarize income, spending, and savings trends.")
        self.ai_insights_btn.clicked.connect(self.run_ai_insights)

        self.ai_budget_btn = QPushButton("  Budget Advisor")
        self.ai_budget_btn.setIcon(qta.icon("fa5s.chart-line", color=BRAND_YELLOW_PALE))
        self.ai_budget_btn.setProperty("report", "true")
        self.ai_budget_btn.setToolTip(
            "Review the selected month (or latest month with data) and get category suggestions."
        )
        self.ai_budget_btn.clicked.connect(self.run_ai_budget_advisor)

        self.ai_fraud_btn = QPushButton("  Anomaly Check")
        self.ai_fraud_btn.setIcon(qta.icon("fa5s.shield-alt", color=BRAND_YELLOW))
        self.ai_fraud_btn.setProperty("report", "true")
        self.ai_fraud_btn.setToolTip("Find unusual charges and possible duplicate transactions.")
        self.ai_fraud_btn.clicked.connect(self.run_ai_fraud_check)

        for btn in (self.ai_insights_btn, self.ai_budget_btn, self.ai_fraud_btn):
            left_layout.addWidget(btn)

        report_card = self._make_card_frame()
        report_card_layout = QVBoxLayout(report_card)
        report_card_layout.setContentsMargins(12, 12, 12, 12)
        report_card_layout.setSpacing(8)

        report_toolbar = QHBoxLayout()
        report_toolbar_lbl = QLabel("Report Output")
        report_toolbar_lbl.setStyleSheet(
            f"font-size: 12px; font-weight: 600; color: {TEXT_SECONDARY};"
        )
        self.copy_report_btn = QPushButton(" Copy Report")
        self.copy_report_btn.setProperty("secondary", "true")
        self.copy_report_btn.setIcon(qta.icon("fa5s.copy", color=TEXT_SECONDARY))
        self.copy_report_btn.setEnabled(False)
        self.copy_report_btn.setToolTip("Copy the current report text to the clipboard.")
        self.copy_report_btn.clicked.connect(self._copy_ai_report)
        report_toolbar.addWidget(report_toolbar_lbl)
        report_toolbar.addStretch()
        report_toolbar.addWidget(self.copy_report_btn)
        report_card_layout.addLayout(report_toolbar)

        self.ai_report_stack = QStackedWidget()
        report_empty = QWidget()
        report_empty_layout = QVBoxLayout(report_empty)
        report_empty_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        report_empty_layout.setSpacing(10)
        report_icon = QLabel()
        report_icon.setFixedSize(60, 60)
        report_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        report_icon.setPixmap(
            qta.icon("fa5s.chart-pie", color=BRAND_YELLOW).pixmap(26, 26)
        )
        report_icon.setStyleSheet(
            f"background: {BRAND_YELLOW_TINT}; border: 1px solid {BRAND_YELLOW_BORDER}; "
            "border-radius: 30px;"
        )
        report_empty_layout.addWidget(report_icon, alignment=Qt.AlignmentFlag.AlignCenter)
        report_title = QLabel("Ready when you are")
        report_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        report_title.setStyleSheet(
            f"font-size: 16px; font-weight: 700; color: {TEXT_PRIMARY};"
        )
        report_empty_layout.addWidget(report_title)
        report_hint = QLabel(
            "Choose a report above to see insights, budget advice, or anomaly checks."
        )
        report_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        report_hint.setWordWrap(True)
        report_hint.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12.5px;")
        report_empty_layout.addWidget(report_hint)
        self.ai_report_stack.addWidget(report_empty)

        self.ai_report_view = QTextEdit()
        self.ai_report_view.setReadOnly(True)
        self.ai_report_view.setStyleSheet(
            f"QTextEdit {{ background: transparent; border: none; padding: 4px; "
            f"color: {TEXT_PRIMARY}; font-size: 13px; }}"
        )
        self.ai_report_stack.addWidget(self.ai_report_view)
        report_card_layout.addWidget(self.ai_report_stack)
        left_layout.addWidget(report_card, stretch=1)
        splitter.addWidget(left_widget)

        # Right: Conversational assistant inside elevated card
        right_widget = self._make_card_frame()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(16, 14, 16, 14)
        right_layout.setSpacing(10)

        chat_header = QHBoxLayout()
        chat_lbl = QLabel("Assistant Chat")
        chat_lbl.setStyleSheet(
            f"font-size: 14px; font-weight: 700; color: {TEXT_PRIMARY};"
        )
        clear_chat_btn = QPushButton("Clear Chat")
        clear_chat_btn.setProperty("secondary", "true")
        clear_chat_btn.clicked.connect(self._clear_chat)
        chat_header.addWidget(chat_lbl)
        chat_header.addStretch()
        chat_header.addWidget(clear_chat_btn)
        right_layout.addLayout(chat_header)

        self.chat_log = QTextEdit()
        self.chat_log.setReadOnly(True)
        self.chat_log.setPlaceholderText("Ask about your spending, trends, or savings...")
        self.chat_log.setStyleSheet(CHAT_LOG_STYLE)
        right_layout.addWidget(self.chat_log, stretch=1)

        chips_row = QHBoxLayout()
        chips_row.setSpacing(6)
        for chip_label, prompt_text in (
            ("Top expenses", "What are my top expenses?"),
            ("Monthly trend", "Show monthly trend"),
            ("Savings rate", "How is my savings rate?"),
            ("This month", "How did I spend this month?"),
            ("Transfers", "Summarize my transfers"),
        ):
            chip = QPushButton(chip_label)
            chip.setProperty("chip", "true")
            chip.setToolTip(prompt_text)
            chip.clicked.connect(lambda _c, q=prompt_text: self._send_chat_question(q))
            chips_row.addWidget(chip)
        chips_row.addStretch()
        right_layout.addLayout(chips_row)

        input_row = QHBoxLayout()
        input_row.setSpacing(8)
        self.chat_input = QLineEdit()
        self.chat_input.setPlaceholderText("Ask a question...")
        self.chat_input.returnPressed.connect(self.run_ai_chat)
        self.ai_chat_btn = QPushButton(" Send")
        self.ai_chat_btn.setIcon(qta.icon("fa5s.paper-plane", color=TEXT_ON_YELLOW))
        self.ai_chat_btn.clicked.connect(self.run_ai_chat)
        input_row.addWidget(self.chat_input, stretch=1)
        input_row.addWidget(self.ai_chat_btn)
        right_layout.addLayout(input_row)

        splitter.addWidget(right_widget)
        splitter.setSizes([500, 560])
        layout.addWidget(splitter, stretch=1)
        return page

    # ------------------------------------------------------------------
    # Data actions
    # ------------------------------------------------------------------

    def _compute_totals(self) -> tuple[float, float, float, float]:
        return compute_totals(self.df)

    def load_csv(self) -> None:
        """Import one or more CSV files into the current session."""
        file_paths, _ = QFileDialog.getOpenFileNames(
            self, "Open CSV", "", "CSV Files (*.csv)"
        )
        if not file_paths:
            return

        default_acc = self.accounts[0] if self.accounts else "Cash"
        frames: list[pd.DataFrame] = []
        total_dropped = 0
        total_reasons: dict[str, int] = {}
        total_warnings: list[str] = []
        try:
            for path in file_paths:
                raw = read_csv_robust(path)
                norm, report = normalize_dataframe_with_report(
                    raw, default_account=default_acc
                )
                frames.append(norm)
                total_dropped += report.dropped_rows
                total_warnings.extend(report.warnings)
                for label, count in report.reasons.items():
                    total_reasons[label] = total_reasons.get(label, 0) + count
        except Exception as exc:  # noqa: BLE001 - report import errors to the user
            QMessageBox.critical(self, "Import Error", str(exc))
            return

        incoming = pd.concat(frames, ignore_index=True) if frames else empty_dataframe()
        merged, added, skipped_dups = merge_transactions(self.df, incoming, deduplicate=True)

        if added > 0:
            if not self.df.empty:
                self._backup_current("pre-import")
            self._push_undo()
            self.df = merged
            self._mark_dirty()
            self.sync_categories_accounts_from_data()
            self.refresh_all()

        msg = f"Imported {added} transaction(s)."
        if skipped_dups:
            msg += f" Skipped {skipped_dups} duplicate(s)."
        if total_dropped:
            msg += f" Ignored {total_dropped} invalid row(s)."
        if total_dropped or skipped_dups or total_warnings:
            details = _format_load_reasons(total_reasons)
            if details:
                msg += f"\n\nSkipped rows:\n{details}"
            if total_warnings:
                msg += "\n\n" + "\n\n".join(total_warnings)
            QMessageBox.warning(self, "Import Finished With Warnings", msg)
        else:
            self.status_bar.showMessage(msg, 6000)

    def save_csv(self) -> None:
        """Export the current transactions to a CSV file."""
        if self.df.empty:
            QMessageBox.information(self, "Nothing to Save", "There is no data to save yet.")
            return
        file_path, _ = QFileDialog.getSaveFileName(self, "Save CSV", "", "CSV Files (*.csv)")
        if not file_path:
            return
        if not file_path.lower().endswith(".csv"):
            file_path += ".csv"
        try:
            # UTF-8 with BOM opens cleanly in Excel on Windows, including
            # descriptions with accents or other non-ASCII characters.
            self.df.to_csv(file_path, index=False, encoding="utf-8-sig")
            self.status_bar.showMessage(f"Exported {len(self.df)} transactions to {file_path}", 5000)
        except Exception as exc:  # noqa: BLE001 - report export errors to the user
            QMessageBox.critical(self, "Export Error", str(exc))

    def backup_now(self) -> None:
        """Write a timestamped snapshot of the current transactions."""
        if self.df.empty:
            QMessageBox.information(
                self, "Nothing to Back Up", "Add some transactions first."
            )
            return
        try:
            path = (
                create_backup_from_dataframe(
                    self.df,
                    label="manual",
                    backup_dir=BACKUP_DIR,
                    cipher_key=self._cipher_key,
                )
                if self._cipher_key is not None
                else create_backup_from_dataframe(
                    self.df, label="manual", backup_dir=BACKUP_DIR
                )
            )
        except Exception as exc:  # noqa: BLE001 - report backup failures
            QMessageBox.critical(self, "Backup Failed", str(exc))
            return
        self.status_bar.showMessage(f"Backup saved to {path}", 8000)

    def restore_backup(self) -> None:
        """Replace current transactions with a chosen backup file."""
        backups = list_backups(BACKUP_DIR)
        if not backups:
            QMessageBox.information(
                self,
                "No Backups Yet",
                "Create a backup first, or let the app make its daily automatic backup.",
            )
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Restore Backup", BACKUP_DIR, "CSV Files (*.csv)"
        )
        if not path:
            return
        reply = QMessageBox.question(
            self,
            "Restore Backup",
            f"Replace the current {len(self.df)} transaction(s) with this backup?\n\n"
            f"{path}\n\nYou can undo this immediately on the Transactions page.",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        default_acc = self.accounts[0] if self.accounts else "Cash"
        try:
            raw = (
                read_csv_robust(path, cipher_key=self._cipher_key)
                if self._cipher_key is not None
                else read_csv_robust(path)
            )
            normalized, report = normalize_dataframe_with_report(
                raw, default_account=default_acc
            )
        except Exception as exc:  # noqa: BLE001 - report restore failures
            QMessageBox.critical(self, "Restore Failed", str(exc))
            return
        if normalized.empty:
            message = "That file contains no valid transactions."
            details = _format_load_reasons(report.reasons)
            if details:
                message += f"\n\nSkipped rows:\n{details}"
            QMessageBox.warning(self, "Empty Backup", message)
            return

        if not self._backup_current("pre-restore"):
            QMessageBox.critical(
                self,
                "Restore Cancelled",
                "A safety backup of the current data could not be created, "
                "so the backup was not restored.",
            )
            return
        self._push_undo()
        self.df = normalized
        self._mark_dirty()
        self.sync_categories_accounts_from_data()
        self.refresh_all()
        message = f"Restored {len(normalized)} transaction(s)."
        if report.dropped_rows:
            message += f" Ignored {report.dropped_rows} invalid row(s)."
        if report.dropped_rows or report.warnings:
            details = _format_load_reasons(report.reasons)
            if details:
                message += f"\n\nSkipped rows:\n{details}"
            if report.warnings:
                message += "\n\n" + "\n\n".join(report.warnings)
            QMessageBox.warning(self, "Restore Finished With Warnings", message)
        else:
            self.status_bar.showMessage(message, 7000)

    def load_sample_data(self) -> None:
        """Merge the bundled sample transactions into the current ledger."""
        if not os.path.exists(SAMPLE_PATH):
            QMessageBox.information(
                self, "Sample Missing", "The bundled sample file could not be found."
            )
            return
        if not self.df.empty:
            reply = QMessageBox.question(
                self,
                "Load Sample Data",
                "Add the bundled sample transactions to your current data?",
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        default_acc = self.accounts[0] if self.accounts else "Cash"
        try:
            raw = read_csv_robust(SAMPLE_PATH)
            normalized, report = normalize_dataframe_with_report(
                raw, default_account=default_acc
            )
        except Exception as exc:  # noqa: BLE001 - report import failures
            QMessageBox.critical(self, "Sample Error", str(exc))
            return
        merged, added, skipped = merge_transactions(
            self.df, normalized, deduplicate=True
        )
        if added > 0:
            self._push_undo()
            self.df = merged
            self._mark_dirty()
            self.sync_categories_accounts_from_data()
            self.refresh_all()
        message = f"Loaded {added} sample transaction(s)."
        if skipped:
            message += f" Skipped {skipped} duplicate(s)."
        if report.dropped_rows:
            message += f" Ignored {report.dropped_rows} invalid row(s)."
        if report.dropped_rows or skipped or report.warnings:
            details = _format_load_reasons(report.reasons)
            if details:
                message += f"\n\nSkipped rows:\n{details}"
            if report.warnings:
                message += "\n\n" + "\n\n".join(report.warnings)
            QMessageBox.warning(self, "Sample Data Loaded With Warnings", message)
        else:
            self.status_bar.showMessage(message, 6000)

    def clear_all_data(self) -> None:
        """Clear all transactions after confirmation."""
        if self.df.empty:
            return
        reply = QMessageBox.question(
            self,
            "Clear All Transactions",
            f"Delete all {len(self.df)} transactions from this session? "
            "A safety backup will be created first, and you can Undo before closing.",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        if not self._backup_current("pre-clear"):
            QMessageBox.critical(
                self,
                "Clear Cancelled",
                "A safety backup could not be created, so your data was not cleared.",
            )
            return
        self._push_undo()
        self.df = empty_dataframe()
        self._mark_dirty()
        self.refresh_all()
        self.status_bar.showMessage("All transactions cleared.", 4000)

    def add_transaction(self) -> None:
        """Validate the quick-entry form and append a transaction."""
        amount = parse_amount(self.amount_input.text())
        if amount is None or amount <= 0:
            QMessageBox.warning(self, "Invalid Amount", "Amount must be a positive number.")
            self.amount_input.setFocus()
            self.amount_input.selectAll()
            return

        tx_type = self.type_input.currentText()
        is_transfer = tx_type == TRANSFER_CATEGORY
        destination = ""
        if is_transfer:
            destination = self.to_account_input.currentText().strip()
            if (
                not destination
                or destination == self.account_input.currentText()
                or self.to_account_input.count() < 2
            ):
                QMessageBox.warning(
                    self,
                    "Invalid Transfer",
                    "Choose a destination account that differs from the source account.",
                )
                return

        new_row = {
            "Date": pd.Timestamp(self.date_input.date().toPyDate()),
            "Type": tx_type,
            "Category": TRANSFER_CATEGORY if is_transfer else self.category_input.currentText(),
            "Account": self.account_input.currentText(),
            "Transfer To": destination,
            "Amount": amount,
            "Description": self.desc_input.text().strip(),
        }
        self._push_undo()
        self.df = pd.concat([self.df, pd.DataFrame([new_row])], ignore_index=True)
        self._mark_dirty()
        self.sync_categories_accounts_from_data()
        self.refresh_all()
        self.amount_input.clear()
        self.desc_input.clear()
        self.status_bar.showMessage(
            "Transfer recorded." if is_transfer else "Transaction added.", 3500
        )

    def open_add_transaction_dialog(self) -> None:
        """Open the modal dialog to add a transaction."""
        suggest = ai_features.suggest_category if ai_features else None
        dlg = TransactionDialog(
            self,
            self.categories,
            self.accounts,
            suggest_fn=suggest,
        )
        if dlg.exec():
            row = dlg.get_transaction()
            self._push_undo()
            self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
            self._mark_dirty()
            self.sync_categories_accounts_from_data()
            self.refresh_all()
            self.status_bar.showMessage("Transaction added.", 3500)

    def _selected_df_indices(self) -> list[int]:
        """Map selected table rows back to ``self.df`` indices."""
        indices: list[int] = []
        seen_rows: set[int] = set()
        for item in self.table.selectedItems():
            row = item.row()
            if row in seen_rows:
                continue
            seen_rows.add(row)
            date_item = self.table.item(row, 0)
            if date_item is not None:
                df_idx = date_item.data(INDEX_ROLE)
                if df_idx is not None and df_idx in self.df.index:
                    indices.append(int(df_idx))
        return indices

    def _update_tx_selection_actions(self) -> None:
        """Enable Edit and Delete only when at least one transaction row is selected."""
        indices = self._selected_df_indices()
        count = len(indices)
        self.edit_tx_btn.setEnabled(count == 1)
        self.delete_tx_btn.setEnabled(count > 0)
        base_summary = getattr(self, "_filtered_summary_base", "")
        if not base_summary:
            return
        if count >= 2:
            selected_sum = float(
                pd.to_numeric(self.df.loc[indices, "Amount"], errors="coerce")
                .fillna(0.0)
                .sum()
            )
            self.filtered_summary_label.setText(
                f"{base_summary}"
                f"&nbsp;&nbsp;·&nbsp;&nbsp;"
                f"Selected: <span style='color:{BRAND_YELLOW};font-weight:600;'>"
                f"{count} ({format_currency(selected_sum)})</span>"
            )
        else:
            self.filtered_summary_label.setText(base_summary)

    def _show_transactions_context_menu(self, pos) -> None:
        """Open a context menu for row actions on the Transactions table."""
        index = self.table.indexAt(pos)
        if index.isValid() and not self.table.selectionModel().isRowSelected(
            index.row(), index.parent()
        ):
            self.table.selectRow(index.row())
        indices = self._selected_df_indices()
        if not indices:
            return

        menu = QMenu(self.table)
        if len(indices) == 1:
            edit_act = menu.addAction(
                qta.icon("fa5s.edit", color=TEXT_PRIMARY), "Edit Transaction"
            )
            edit_act.triggered.connect(self.edit_selected_transaction)

        dup_act = menu.addAction(
            qta.icon("fa5s.clone", color=TEXT_SECONDARY),
            "Duplicate to Today"
            if len(indices) == 1
            else f"Duplicate {len(indices)} to Today",
        )
        dup_act.triggered.connect(self.duplicate_selected_transactions)

        non_transfer = [
            idx for idx in indices if str(self.df.at[idx, "Type"]) != TRANSFER_CATEGORY
        ]
        if non_transfer:
            cat_act = menu.addAction(
                qta.icon("fa5s.tags", color=TEXT_SECONDARY), "Set Category..."
            )
            cat_act.triggered.connect(self.bulk_set_category)
            if ai_features is not None:
                tag_act = menu.addAction(
                    qta.icon("fa5s.magic", color=BRAND_YELLOW), "Auto-Tag Selected"
                )
                tag_act.triggered.connect(self.auto_tag_selected_transactions)

        menu.addSeparator()
        del_act = menu.addAction(
            qta.icon("fa5s.trash", color=TEXT_SECONDARY),
            "Delete" if len(indices) == 1 else f"Delete ({len(indices)})",
        )
        del_act.triggered.connect(self.delete_selected_transactions)
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def _show_recent_context_menu(self, pos) -> None:
        """Open a quick context menu on the Overview recent transactions table."""
        index = self.recent_table.indexAt(pos)
        if not index.isValid():
            return
        date_item = self.recent_table.item(index.row(), 0)
        if date_item is None:
            return
        df_idx = date_item.data(INDEX_ROLE)
        if df_idx is None or int(df_idx) not in self.df.index:
            return
        target_idx = int(df_idx)

        menu = QMenu(self.recent_table)
        edit_act = menu.addAction(
            qta.icon("fa5s.edit", color=TEXT_PRIMARY), "Edit Transaction"
        )
        edit_act.triggered.connect(lambda: self._edit_transaction_at_index(target_idx))
        dup_act = menu.addAction(
            qta.icon("fa5s.clone", color=TEXT_SECONDARY), "Duplicate to Today"
        )
        dup_act.triggered.connect(
            lambda: self._duplicate_indices_to_today([target_idx])
        )
        view_act = menu.addAction(
            qta.icon("fa5s.list-alt", color=TEXT_SECONDARY), "View in Transactions"
        )
        view_act.triggered.connect(lambda: self._reveal_transaction_in_table(target_idx))
        menu.exec(self.recent_table.viewport().mapToGlobal(pos))

    def _reveal_transaction_in_table(self, df_idx: int) -> None:
        """Jump to the Transactions page and highlight ``df_idx``."""
        self.reset_filters()
        self._switch_page(1)
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.data(INDEX_ROLE) == df_idx:
                self.table.selectRow(row)
                self.table.scrollToItem(item)
                break

    def _duplicate_indices_to_today(self, indices: list[int]) -> None:
        """Clone transactions at ``indices`` with today's date."""
        valid = [idx for idx in indices if idx in self.df.index]
        if not valid:
            return
        today = pd.Timestamp(QDate.currentDate().toPyDate())
        clones = self.df.loc[valid].copy()
        clones["Date"] = today
        self._push_undo()
        self.df = pd.concat([self.df, clones], ignore_index=True)
        self._mark_dirty()
        self.refresh_all()
        self.status_bar.showMessage(
            f"Duplicated {len(valid)} transaction(s) to today.", 3500
        )

    def duplicate_selected_transactions(self) -> None:
        """Duplicate all selected rows in the Transactions table to today."""
        self._duplicate_indices_to_today(self._selected_df_indices())

    def bulk_set_category(self) -> None:
        """Assign a single category to all selected non-transfer transactions."""
        indices = [
            idx
            for idx in self._selected_df_indices()
            if str(self.df.at[idx, "Type"]) != TRANSFER_CATEGORY
        ]
        if not indices:
            return
        choices = [name for name in self.categories if name != TRANSFER_CATEGORY]
        if not choices:
            return
        category, ok = QInputDialog.getItem(
            self,
            "Set Category",
            f"Category for {len(indices)} selected transaction(s):",
            choices,
            0,
            False,
        )
        if not ok or not category:
            return
        self._push_undo()
        self.df.loc[indices, "Category"] = category
        self._mark_dirty()
        self.refresh_all()
        self.status_bar.showMessage(
            f"Updated category to '{category}' for {len(indices)} transaction(s).",
            4000,
        )

    def auto_tag_selected_transactions(self) -> None:
        """Auto-categorize selected non-transfer rows that have descriptions."""
        if not self._check_ai_ready() or ai_features is None:
            return
        indices = [
            idx
            for idx in self._selected_df_indices()
            if str(self.df.at[idx, "Type"]) != TRANSFER_CATEGORY
            and str(self.df.at[idx, "Description"] or "").strip()
        ]
        if not indices:
            QMessageBox.information(
                self,
                "Auto-Tag Selected",
                "Select one or more non-transfer transactions with descriptions.",
            )
            return
        categories = [name for name in self.categories if name != TRANSFER_CATEGORY]
        rows = [
            (idx, str(self.df.at[idx, "Description"]).strip()) for idx in indices
        ]

        def worker() -> str:
            updates: list[tuple[int, str, str]] = []
            for idx, desc in rows:
                suggested = ai_features.suggest_category(desc, categories)
                if suggested and suggested in categories:
                    updates.append((idx, desc, suggested))
            return json.dumps(updates)

        self._run_ai_task(
            worker,
            self._apply_bulk_auto_tag,
            f"Auto-tagging {len(rows)} transaction(s)...",
        )

    def _apply_bulk_auto_tag(self, payload: str) -> None:
        try:
            updates = json.loads(payload)
        except Exception:  # noqa: BLE001
            return
        if not isinstance(updates, list):
            return
        changed = [
            (int(idx), str(cat))
            for idx, orig_desc, cat in updates
            if int(idx) in self.df.index
            and str(self.df.at[int(idx), "Description"] or "").strip() == str(orig_desc)
            and str(self.df.at[int(idx), "Category"]) != str(cat)
        ]
        if not changed:
            self.status_bar.showMessage("Selected transactions already match suggested categories.", 4000)
            return
        self._push_undo()
        for idx, cat in changed:
            self.df.at[idx, "Category"] = cat
        self._mark_dirty()
        self.refresh_all()
        self.status_bar.showMessage(
            f"Auto-tagged {len(changed)} transaction(s).", 4000
        )

    def _edit_transaction_at_index(self, idx: int) -> None:
        """Open the edit dialog for a specific DataFrame row index."""
        if idx not in self.df.index:
            return
        row_data = {str(key): value for key, value in self.df.loc[idx].to_dict().items()}
        suggest = ai_features.suggest_category if ai_features else None
        dlg = TransactionDialog(
            self,
            self.categories,
            self.accounts,
            initial=row_data,
            suggest_fn=suggest,
        )
        if dlg.exec():
            updated = dlg.get_transaction()
            self._push_undo()
            for col in COLUMNS:
                self.df.at[idx, col] = updated[col]
            self._mark_dirty()
            self.sync_categories_accounts_from_data()
            self.refresh_all()
            self.status_bar.showMessage("Transaction updated.", 3500)

    def _edit_recent_transaction(self, row: int, _col: int) -> None:
        """Edit a transaction double-clicked in the Overview recent list."""
        date_item = self.recent_table.item(row, 0)
        if date_item is None:
            return
        df_idx = date_item.data(INDEX_ROLE)
        if df_idx is not None:
            self._edit_transaction_at_index(int(df_idx))

    def edit_selected_transaction(self) -> None:
        """Edit the currently selected transaction in a modal dialog."""
        indices = self._selected_df_indices()
        if not indices:
            QMessageBox.information(self, "No Selection", "Select a transaction row to edit.")
            return
        self._edit_transaction_at_index(indices[0])

    def delete_selected_transactions(self) -> None:
        """Delete all selected transaction rows after confirmation."""
        indices = self._selected_df_indices()
        if not indices:
            return
        reply = QMessageBox.question(
            self,
            "Delete Transactions",
            f"Delete {len(indices)} selected transaction(s)?",
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._push_undo()
        self.df = self.df.drop(index=indices).reset_index(drop=True)
        self._mark_dirty()
        self.refresh_all()
        self.status_bar.showMessage(f"Deleted {len(indices)} transaction(s).", 4000)

    # ------------------------------------------------------------------
    # Refresh & rendering
    # ------------------------------------------------------------------

    def refresh_all(self) -> None:
        """Refresh every UI component from current data and settings."""
        self.df = ensure_dtypes(self.df)
        self._refresh_dropdown_choices()
        self._refresh_period_selectors()
        self._refresh_overview_metrics()
        self.update_table()
        self.update_budgets_view()
        self.autosave()

    def _refresh_dropdown_choices(self) -> None:
        """Keep quick-add and filter combo boxes synchronized with settings."""
        category_names = [name for name in self.categories if name != TRANSFER_CATEGORY]
        self._sync_combo(self.category_input, category_names)
        self._sync_combo(self.account_input, self.accounts)
        self._sync_combo(self.to_account_input, self.accounts)
        self._sync_combo(self.filter_cat_combo, ["All", *category_names])
        self._sync_combo(self.filter_acc_combo, ["All", *self.accounts])
        if self.type_input.currentText() == TRANSFER_CATEGORY:
            self._ensure_distinct_quick_accounts()

    @staticmethod
    def _sync_combo(combo: QComboBox, items: list[str]) -> None:
        current = combo.currentText()
        combo.blockSignals(True)
        try:
            combo.clear()
            combo.addItems(items)
            idx = combo.findText(current)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        finally:
            combo.blockSignals(False)

    def _refresh_period_selectors(self) -> None:
        months = available_months(self.df)
        self._sync_combo(self.overview_period_combo, ["All Time", *months])
        # Budgets are monthly: include the current calendar month so a budget
        # can be prepared before the first transaction arrives, plus any month
        # with saved custom limits. Comparing all-time spend against a monthly
        # limit would be misleading, so "All Time" is not offered here.
        budget_months = set(months)
        budget_months.update(self.settings.monthly_budgets)
        budget_months.add(QDate.currentDate().toString("yyyy-MM"))
        self._sync_combo(self.budget_month_combo, sorted(budget_months, reverse=True))

    def _refresh_overview_metrics(self) -> None:
        period = self.overview_period_combo.currentText()
        if period and period != "All Time":
            dates = pd.to_datetime(self.df["Date"], errors="coerce")
            scoped_df = self.df.loc[dates.dt.to_period("M").astype(str) == period].copy()
        else:
            scoped_df = self.df

        self.overview_empty_banner.setVisible(self.df.empty)
        income, expense, savings, rate = compute_totals(scoped_df)
        self.update_dashboard(income, expense, savings, rate)
        total_savings = compute_totals(self.df)[2]
        self.update_goal(total_savings)
        self.update_chart(scoped_df)
        self._update_accounts_summary(scoped_df)
        self._update_recent_transactions(scoped_df)

    def update_dashboard(
        self, income: float, expense: float, savings: float, rate: float
    ) -> None:
        """Update summary card values."""
        self.income_value.setText(format_currency(income))
        self.expense_value.setText(format_currency(expense))
        self.savings_value.setText(format_currency(savings))
        savings_color = BRAND_YELLOW if savings >= 0 else TEXT_PRIMARY
        self.savings_value.setStyleSheet(
            f"font-size: 27px; font-weight: 700; color: {savings_color}; border: none;"
        )
        self.rate_value.setText(f"{rate:.1f}%")

    @staticmethod
    def _format_currency(value: float) -> str:
        return format_currency(value)

    def set_savings_goal(self) -> None:
        """Prompt the user for a new savings target."""
        value, ok = QInputDialog.getDouble(
            self, "Set Goal", "Target amount ($):", self.savings_goal, 1, 1e9, 2
        )
        if ok:
            self.savings_goal = value
            self._persist_settings()
            self.update_goal(self._compute_totals()[2])

    def update_goal(self, savings: float) -> None:
        """Update the savings-goal progress bar and label."""
        if self.savings_goal <= 0:
            self.goal_bar.setValue(0)
            self.goal_label.setText("Savings Goal Progress")
            return
        pct_raw = (savings / self.savings_goal) * 100.0
        clamped = max(0, min(int(pct_raw), 100))
        self.goal_bar.setValue(clamped)
        suffix = " · Goal reached!" if pct_raw >= 100.0 else ""
        self.goal_label.setText(
            f"Savings Goal Progress: {format_currency(savings)} / "
            f"{format_currency(self.savings_goal)} ({max(0.0, pct_raw):.1f}%){suffix}"
        )

    def update_chart(self, scoped_df: pd.DataFrame | None = None) -> None:
        """Render the cash-flow and expense donut charts."""
        target_df = self.df if scoped_df is None else scoped_df
        render_overview_charts(self.canvas.figure, target_df)
        self.canvas.draw()

    def _update_accounts_summary(self, scoped_df: pd.DataFrame) -> None:
        period = self.overview_period_combo.currentText()
        as_of = None
        if period and period != "All Time":
            as_of = pd.Period(period, freq="M").end_time.normalize()
        rows = compute_account_balances(
            self.df,
            opening_balances=self.settings.account_opening_balances,
            as_of=as_of,
        )
        period_rows = {
            item["account"]: item for item in compute_account_balances(scoped_df)
        }
        self.accounts_table.clearSpans()
        if not rows:
            self.accounts_table.setRowCount(1)
            empty_item = QTableWidgetItem("No account activity yet")
            empty_item.setForeground(QColor(TEXT_MUTED))
            empty_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.accounts_table.setItem(0, 0, empty_item)
            self.accounts_table.setSpan(0, 0, 1, 4)
            return
        self.accounts_table.setRowCount(len(rows))
        through = f" through {as_of.strftime('%Y-%m-%d')}" if as_of is not None else ""
        for r, item in enumerate(rows):
            account = item["account"]
            period_item = period_rows.get(account, {})
            income = float(period_item.get("income", 0.0))
            expense = float(period_item.get("expense", 0.0))
            try:
                opening = float(
                    self.settings.account_opening_balances.get(account, 0.0)
                )
            except (TypeError, ValueError):
                opening = 0.0

            self.accounts_table.setItem(r, 0, QTableWidgetItem(account))
            inc_item = QTableWidgetItem(format_compact_currency(income))
            inc_item.setToolTip(format_currency(income))
            inc_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            exp_item = QTableWidgetItem(format_compact_currency(expense))
            exp_item.setToolTip(format_currency(expense))
            exp_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            balance_item = QTableWidgetItem(format_compact_currency(item["balance"]))
            balance_item.setToolTip(
                f"Opening {format_currency(opening)}"
                f" + income {format_currency(item['income'])}"
                f" - expenses {format_currency(item['expense'])}"
                f" + transfers in {format_currency(item['transfers_in'])}"
                f" - transfers out {format_currency(item['transfers_out'])}"
                f"{through}"
            )
            balance_item.setTextAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
            )
            balance_item.setForeground(
                QColor(COLOR_INCOME if item["balance"] >= 0 else COLOR_EXPENSE)
            )
            self.accounts_table.setItem(r, 1, inc_item)
            self.accounts_table.setItem(r, 2, exp_item)
            self.accounts_table.setItem(r, 3, balance_item)

    def open_opening_balances(self) -> None:
        """Edit the starting balance for each account."""
        accounts = list(self.accounts)
        for name in self.settings.account_opening_balances:
            if name not in accounts:
                accounts.append(name)
        dlg = OpeningBalancesDialog(
            self, accounts, self.settings.account_opening_balances
        )
        if dlg.exec():
            self.settings.account_opening_balances = {
                name: value
                for name, value in dlg.values().items()
                if abs(value) >= 0.005
            }
            self._persist_settings()
            self._refresh_overview_metrics()
            self.status_bar.showMessage("Opening balances saved.", 3500)

    def _update_recent_transactions(self, scoped_df: pd.DataFrame) -> None:
        self.recent_table.clearSpans()
        if scoped_df.empty:
            self.recent_table.setRowCount(1)
            message = (
                "No transactions yet"
                if self.df.empty
                else "No transactions in this period"
            )
            empty_item = QTableWidgetItem(message)
            empty_item.setForeground(QColor(TEXT_MUTED))
            empty_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.recent_table.setItem(0, 0, empty_item)
            self.recent_table.setSpan(0, 0, 1, 4)
            return
        recent = scoped_df.sort_values("Date", ascending=False).head(8)
        self.recent_table.setRowCount(len(recent))
        for r, (df_idx, row) in enumerate(recent.iterrows()):
            dt = pd.to_datetime(row["Date"], errors="coerce")
            date_str = dt.strftime("%b %d") if pd.notna(dt) else ""
            date_item = QTableWidgetItem(date_str)
            date_item.setData(INDEX_ROLE, int(str(df_idx)))
            date_item.setForeground(QColor(TEXT_SECONDARY))
            if pd.notna(dt):
                date_item.setToolTip(dt.strftime("%Y-%m-%d"))
            amt = float(row["Amount"])
            tx_type = str(row["Type"])
            is_income = tx_type == "Income"
            is_transfer = tx_type == TRANSFER_CATEGORY
            amt_text = (
                f"↔ {format_currency_short(amt)}"
                if is_transfer
                else f"+{format_currency_short(amt)}"
                if is_income
                else f"−{format_currency_short(amt)}"
            )

            cat_text = str(row["Category"])
            cat_item = QTableWidgetItem(cat_text)
            cat_item.setToolTip(cat_text)
            self.recent_table.setItem(r, 0, date_item)
            self.recent_table.setItem(r, 1, cat_item)
            amt_item = QTableWidgetItem(amt_text)
            if is_transfer:
                amt_item.setToolTip(
                    f"Transfer {row['Account']} → {row.get('Transfer To', '')}"
                )
            else:
                amt_item.setToolTip(
                    f"+{format_currency(amt)}" if is_income else f"-{format_currency(amt)}"
                )
            amt_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            amt_item.setForeground(
                QColor(
                    COLOR_TRANSFER
                    if is_transfer
                    else COLOR_INCOME
                    if is_income
                    else COLOR_EXPENSE
                )
            )
            self.recent_table.setItem(r, 2, amt_item)
            desc_text = str(row.get("Description", ""))
            if is_transfer:
                route = f"{row['Account']} → {row.get('Transfer To', '')}"
                desc_text = f"{route} · {desc_text}" if desc_text else route
            desc_item = QTableWidgetItem(desc_text)
            desc_item.setToolTip(desc_text)
            self.recent_table.setItem(r, 3, desc_item)

    def update_table(self) -> None:
        """Filter and render the main transactions table."""
        date_from = None
        date_to = None
        if self.date_filter_chk.isChecked():
            date_from = pd.Timestamp(self.filter_from_date.date().toPyDate())
            date_to = pd.Timestamp(self.filter_to_date.date().toPyDate())

        filtered = filter_transactions(
            self.df,
            search=self.search_input.text(),
            tx_type=self.filter_type_combo.currentText(),
            category=self.filter_cat_combo.currentText(),
            account=self.filter_acc_combo.currentText(),
            date_from=date_from,
            date_to=date_to,
        )
        self._update_filter_toggle_label()

        f_inc, f_exp, f_net, _ = compute_totals(filtered)
        net_color = COLOR_INCOME if f_net >= 0 else COLOR_EXPENSE
        self._filtered_summary_base = (
            f"<span style='color:{TEXT_PRIMARY};font-weight:600;'>"
            f"{len(filtered)}</span> of {len(self.df)} transactions"
            f"&nbsp;&nbsp;·&nbsp;&nbsp;"
            f"Income: <span style='color:{COLOR_INCOME};font-weight:600;'>"
            f"{format_currency(f_inc)}</span>"
            f"&nbsp;&nbsp;·&nbsp;&nbsp;"
            f"Expenses: <span style='color:{COLOR_EXPENSE};font-weight:600;'>"
            f"{format_currency(f_exp)}</span>"
            f"&nbsp;&nbsp;·&nbsp;&nbsp;"
            f"Net: <span style='color:{net_color};font-weight:600;'>"
            f"{format_currency(f_net)}</span>"
        )
        self.filtered_summary_label.setText(self._filtered_summary_base)

        if filtered.empty:
            if self.df.empty:
                self.tx_empty_title.setText("No transactions yet")
                self.tx_empty_hint.setText(
                    "Add your first transaction above or import a CSV from the sidebar."
                )
            else:
                self.tx_empty_title.setText("No matching transactions")
                self.tx_empty_hint.setText(
                    "Try clearing a filter or widening the date range."
                )
            self.tx_stack.setCurrentWidget(self.tx_empty)
        else:
            self.tx_stack.setCurrentWidget(self.table)

        # Sort newest first before populating, temporarily disabling header sorting
        if not filtered.empty:
            filtered = filtered.sort_values("Date", ascending=False)

        self.table.setSortingEnabled(False)
        self.table.setUpdatesEnabled(False)
        try:
            self.table.setRowCount(len(filtered))
            for row_pos, (df_idx, row) in enumerate(filtered.iterrows()):
                dt = pd.to_datetime(row["Date"], errors="coerce")
                date_str = dt.strftime("%Y-%m-%d") if pd.notna(dt) else ""
                date_item = QTableWidgetItem(date_str)
                date_item.setData(INDEX_ROLE, int(str(df_idx)))

                tx_type = str(row["Type"])
                if tx_type == "Income":
                    type_color, type_icon = BRAND_YELLOW, "fa5s.arrow-down"
                elif tx_type == "Expense":
                    type_color, type_icon = TEXT_PRIMARY, "fa5s.arrow-up"
                else:
                    type_color, type_icon = TEXT_SECONDARY, "fa5s.exchange-alt"
                type_item = QTableWidgetItem(
                    qta.icon(type_icon, color=type_color), tx_type
                )
                type_item.setForeground(QColor(type_color))

                cat_item = QTableWidgetItem(str(row["Category"]))
                acc_item = QTableWidgetItem(str(row["Account"]))
                transfer_to = str(row.get("Transfer To", "") or "")
                to_item = QTableWidgetItem(transfer_to)
                if transfer_to:
                    to_item.setToolTip(f"{row['Account']} → {transfer_to}")

                amt = float(row["Amount"])
                if tx_type == TRANSFER_CATEGORY:
                    amount_text = f"↔ {format_currency(amt)}"
                    amount_color = TEXT_SECONDARY
                elif tx_type == "Income":
                    amount_text = f"+{format_currency(amt)}"
                    amount_color = BRAND_YELLOW
                else:
                    amount_text = f"−{format_currency(amt)}"
                    amount_color = TEXT_PRIMARY
                amt_item = NumericTableItem(amount_text, amt)
                amt_item.setForeground(QColor(amount_color))
                amt_item.setTextAlignment(
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                )

                desc_item = QTableWidgetItem(str(row.get("Description", "")))
                desc_item.setToolTip(str(row.get("Description", "")))

                self.table.setItem(row_pos, 0, date_item)
                self.table.setItem(row_pos, 1, type_item)
                self.table.setItem(row_pos, 2, cat_item)
                self.table.setItem(row_pos, 3, acc_item)
                self.table.setItem(row_pos, 4, to_item)
                self.table.setItem(row_pos, 5, amt_item)
                self.table.setItem(row_pos, 6, desc_item)
        finally:
            self.table.setUpdatesEnabled(True)
            self.table.setSortingEnabled(True)
            self._update_tx_selection_actions()

    def update_budgets_view(self) -> None:
        """Render the budgets table and chart for the selected period."""
        month = self.budget_month_combo.currentText()
        limits = budget_limits_for_month(self.settings, month)
        rows = compute_budget_progress(self.df, limits, month=month)

        budgeted = [item for item in rows if item["limit"] > 0]
        total_limit = sum(item["limit"] for item in budgeted)
        total_spent = sum(item["spent"] for item in budgeted)
        remaining = total_limit - total_spent
        self.budget_total_value.setText(format_currency_short(total_limit))
        self.budget_spent_value.setText(format_currency_short(total_spent))
        self.budget_remaining_value.setText(format_currency_short(remaining))
        remaining_color = BRAND_YELLOW if remaining >= 0 else TEXT_PRIMARY
        self.budget_remaining_value.setStyleSheet(
            f"color: {remaining_color}; font-size: 16px; font-weight: 700; "
            "background: transparent;"
        )

        self._update_budget_scope(month)
        self.budget_table.setRowCount(len(rows))
        for r, item in enumerate(rows):
            cat_item = QTableWidgetItem(item["category"])
            spent_item = QTableWidgetItem(format_currency_short(item["spent"]))
            spent_item.setToolTip(format_currency(item["spent"]))
            spent_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            limit_text = format_currency_short(item["limit"]) if item["limit"] > 0 else "Unset"
            limit_item = QTableWidgetItem(limit_text)
            if item["limit"] > 0:
                limit_item.setToolTip(format_currency(item["limit"]))
            limit_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            rem_text = format_currency_short(item["remaining"]) if item["limit"] > 0 else "-"
            rem_item = QTableWidgetItem(rem_text)
            if item["limit"] > 0:
                rem_item.setToolTip(format_currency(item["remaining"]))
            rem_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            if item["limit"] > 0 and item["remaining"] < 0:
                rem_item.setForeground(QColor(BRAND_YELLOW))

            pct_text = f"{item['percent']:.0f}%" if item["limit"] > 0 else "-"
            pct_item = QTableWidgetItem(pct_text)
            pct_item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

            status_item = QTableWidgetItem(
                {
                    "Over Budget": "Over",
                    "Near Limit": "Near",
                    "On Track": "On Track",
                    "No Budget": "No Budget",
                }.get(item["status"], item["status"])
            )
            status_item.setToolTip(item["status"])
            status_colors = {
                "Over Budget": BRAND_YELLOW,
                "Near Limit": BRAND_YELLOW_PALE,
                "On Track": TEXT_SECONDARY,
                "No Budget": TEXT_MUTED,
            }
            status_item.setForeground(
                QColor(status_colors.get(item["status"], TEXT_SECONDARY))
            )
            if item["status"] == "Over Budget":
                font = status_item.font()
                font.setBold(True)
                status_item.setFont(font)

            self.budget_table.setItem(r, 0, cat_item)
            self.budget_table.setItem(r, 1, spent_item)
            self.budget_table.setItem(r, 2, limit_item)
            self.budget_table.setItem(r, 3, rem_item)
            self.budget_table.setItem(r, 4, pct_item)
            self.budget_table.setItem(r, 5, status_item)

        render_budget_chart(self.budget_canvas.figure, rows)
        self.budget_canvas.draw()

    def _update_budget_scope(self, month: str) -> None:
        """Show whether the selected month uses defaults or custom limits."""
        custom = month != "All Time" and month in self.settings.monthly_budgets
        if custom:
            self.budget_scope_badge.setText("Custom")
            self.budget_scope_badge.setStyleSheet(
                f"color: {BRAND_YELLOW}; font-size: 11px; font-weight: 600; "
                f"background: {BRAND_YELLOW_TINT}; padding: 4px 10px; "
                f"border: 1px solid {BRAND_YELLOW_BORDER}; border-radius: 10px;"
            )
            self.budget_scope_badge.setToolTip(
                f"Using custom limits for {month}. New months start from your defaults."
            )
        else:
            self.budget_scope_badge.setText("Defaults")
            self.budget_scope_badge.setStyleSheet(
                f"color: {TEXT_SECONDARY}; font-size: 11px; font-weight: 600; "
                f"background: {BG_CARD}; padding: 4px 10px; border: 1px solid {BORDER_SUBTLE}; "
                "border-radius: 10px;"
            )
            self.budget_scope_badge.setToolTip(
                "Using your default limits. Editing a limit customizes only this month."
            )
        self.reset_budget_btn.setVisible(custom)

    def edit_selected_budget(self) -> None:
        """Set or update the budget limit for a category in the selected month."""
        row = self.budget_table.currentRow()
        if row >= 0 and self.budget_table.item(row, 0) is not None:
            category = self.budget_table.item(row, 0).text()
        else:
            category, ok = QInputDialog.getItem(
                self, "Select Category", "Category:", self.categories, 0, False
            )
            if not ok or not category:
                return

        month = self.budget_month_combo.currentText()
        limits = budget_limits_for_month(self.settings, month)
        current_limit = float(limits.get(category, 300.0))
        scope = f"for {month}" if month != "All Time" else "(default)"
        value, ok = QInputDialog.getDouble(
            self,
            f"Budget for {category}",
            f"Monthly limit {scope} ($0 removes budget):",
            current_limit,
            0.0,
            1_000_000.0,
            2,
        )
        if not ok:
            return

        if month != "All Time":
            # Seed the month from its effective limits so a single edit keeps
            # every other category at the value the user was just looking at.
            month_limits = dict(limits)
            if value <= 0:
                month_limits.pop(category, None)
            else:
                month_limits[category] = value
            self.settings.monthly_budgets[month] = month_limits
            scope_label = month
        else:
            if value <= 0:
                self.settings.budgets.pop(category, None)
            else:
                self.settings.budgets[category] = value
            scope_label = "default"
        self._persist_settings()
        self.update_budgets_view()
        self.status_bar.showMessage(
            f"Updated {category} budget ({scope_label}).", 3500
        )

    def _show_budget_context_menu(self, pos) -> None:
        """Open a context menu for budget rows."""
        index = self.budget_table.indexAt(pos)
        if not index.isValid():
            return
        self.budget_table.selectRow(index.row())
        cat_item = self.budget_table.item(index.row(), 0)
        if cat_item is None:
            return
        category = cat_item.text()

        menu = QMenu(self.budget_table)
        edit_act = menu.addAction(
            qta.icon("fa5s.edit", color=TEXT_PRIMARY), f"Edit '{category}' Limit"
        )
        edit_act.triggered.connect(self.edit_selected_budget)
        filter_act = menu.addAction(
            qta.icon("fa5s.filter", color=TEXT_SECONDARY),
            f"View '{category}' Transactions",
        )
        filter_act.triggered.connect(
            lambda: self._view_category_transactions(category)
        )
        menu.exec(self.budget_table.viewport().mapToGlobal(pos))

    def _view_category_transactions(self, category: str) -> None:
        """Jump to Transactions filtered to ``category``."""
        self.reset_filters()
        idx = self.filter_cat_combo.findText(category)
        if idx >= 0:
            self.filter_cat_combo.setCurrentIndex(idx)
        self.filters_toggle.setChecked(True)
        self._switch_page(1)

    def reset_month_budgets(self) -> None:
        """Remove custom limits for the selected month and restore defaults."""
        month = self.budget_month_combo.currentText()
        if month == "All Time" or month not in self.settings.monthly_budgets:
            return
        del self.settings.monthly_budgets[month]
        self._persist_settings()
        self.update_budgets_view()
        self.status_bar.showMessage(f"Restored default budgets for {month}.", 3500)

    def export_chart(self) -> None:
        """Save the active chart canvas as a PNG image."""
        path, _ = QFileDialog.getSaveFileName(self, "Save Chart", "", "PNG Files (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        figure = (
            self.budget_canvas.figure
            if self.pages.currentIndex() == 2
            else self.canvas.figure
        )
        try:
            figure.savefig(
                path,
                dpi=150,
                facecolor=figure.get_facecolor(),
                bbox_inches="tight",
                pad_inches=0.25,
            )
            self.status_bar.showMessage(f"Saved chart to {path}", 4500)
        except Exception as exc:  # noqa: BLE001 - report export errors to the user
            QMessageBox.critical(self, "Error", str(exc))

    # ------------------------------------------------------------------
    # AI actions
    # ------------------------------------------------------------------

    def _refresh_ai_status_ui(self) -> None:
        if ai_features is None:
            text = "AI Unavailable"
            online = False
        else:
            online, text = ai_features.get_ai_status()
        color = BRAND_YELLOW if online else TEXT_SECONDARY
        bg_tint = BRAND_YELLOW_TINT if online else BG_CARD
        border_tint = BRAND_YELLOW_BORDER if online else BORDER_SUBTLE
        display_text = (
            "Offline Engine"
            if not online and text == "Offline Analytics Engine"
            else text
        )
        self.ai_status_label.setText(f"Mode: {display_text}")
        self.ai_status_label.setToolTip(
            "Using local analytics. Configure an API key for online AI."
            if not online
            else f"Connected to {text}."
        )
        self.ai_status_label.setStyleSheet(
            f"background: {bg_tint}; border: 1px solid {border_tint}; border-radius: 8px; "
            f"padding: 6px 12px; font-size: 12px; font-weight: 600; color: {color};"
        )
        self.sidebar_ai_badge.setText(f"AI: {display_text}")
        self.sidebar_ai_badge.setToolTip(
            "Using local analytics. Configure an API key for online AI."
            if not online
            else f"Connected to {text}."
        )
        self.sidebar_ai_badge.setStyleSheet(
            f"background: {bg_tint}; color: {color}; border: 1px solid {border_tint}; "
            "border-radius: 8px; padding: 7px 10px; font-size: 11px; "
            "font-weight: 600;"
        )

    def _check_ai_ready(self) -> bool:
        if ai_features is None:
            QMessageBox.warning(
                self,
                "AI Error",
                f"ai_features.py import failed.\nDetails: {AI_IMPORT_ERROR}",
            )
            return False
        return True

    def _set_ai_buttons_enabled(self, enabled: bool) -> None:
        for button in (
            self.ai_insights_btn,
            self.ai_category_btn,
            self.ai_budget_btn,
            self.ai_fraud_btn,
            self.ai_chat_btn,
        ):
            button.setEnabled(enabled)
        self.chat_input.setEnabled(enabled)
        self.ai_loading_bar.setVisible(not enabled)

    def _run_ai_task(
        self,
        worker: Callable[[], str | None],
        on_success: Callable[[str], None],
        status_text: str = "Running AI analysis...",
    ) -> None:
        if self.ai_thread is not None and self.ai_thread.isRunning():
            return

        self._set_ai_buttons_enabled(False)
        self.status_bar.showMessage(status_text)
        thread = AIWorker(worker)
        self.ai_thread = thread
        thread.finished_signal.connect(on_success)
        thread.error_signal.connect(self._show_ai_error)
        thread.finished.connect(self._on_ai_finished)
        thread.start()

    def _on_ai_finished(self) -> None:
        self._set_ai_buttons_enabled(True)
        thread = self.ai_thread
        self.ai_thread = None
        if thread is not None:
            thread.deleteLater()
        self.status_bar.showMessage("Ready", 2500)

    def run_ai_insights(self) -> None:
        """Request spending insights and render in the AI Hub report panel."""
        if not self._check_ai_ready() or ai_features is None:
            return
        df = self.df.copy()
        self._run_ai_task(
            lambda: ai_features.analyze_spending(df),
            lambda res: self._display_ai_report("Financial Insights", res),
            "Generating financial insights...",
        )

    def run_ai_budget_advisor(self) -> None:
        """Request budget advice and render in the AI Hub report panel."""
        if not self._check_ai_ready() or ai_features is None:
            return
        month = self.budget_month_combo.currentText()
        scoped = slice_by_month(self.df, month)
        if scoped.empty or not scoped["Type"].eq("Expense").any():
            # Early in a new month the selected month may have no expenses yet;
            # fall back to the most recent month that does.
            expense_months = available_months(self.df.loc[self.df["Type"] == "Expense"])
            if expense_months:
                month = expense_months[0]
                scoped = slice_by_month(self.df, month)
        budgets = budget_limits_for_month(self.settings, month)
        self._run_ai_task(
            lambda: ai_features.budget_advice(scoped, budgets),
            lambda res: self._display_ai_report("Budget Advisor", res),
            f"Evaluating budgets for {month}..."
            if month != "All Time"
            else "Evaluating budgets...",
        )

    def run_ai_fraud_check(self) -> None:
        """Request anomaly/duplicate check and render in the AI Hub report panel."""
        if not self._check_ai_ready() or ai_features is None:
            return
        df = self.df.copy()
        self._run_ai_task(
            lambda: ai_features.detect_unusual_spending(df),
            lambda res: self._display_ai_report("Anomaly Check", res),
            "Scanning transactions for anomalies...",
        )

    def _display_ai_report(self, title: str, result: str) -> None:
        safe_title = html.escape(title)
        safe_body = _format_ai_report_body(result)
        self.ai_report_view.setHtml(
            f"<div style='font-family: Segoe UI, sans-serif; color: {TEXT_PRIMARY};'>"
            f"<div style='font-size: 15px; font-weight: 700; color: {BRAND_YELLOW}; "
            f"margin-bottom: 10px; padding-bottom: 6px; border-bottom: 1px solid {BORDER_SUBTLE};'>"
            f"{safe_title}</div>"
            f"<div style='font-size: 13px; line-height: 1.5; color: {TEXT_PRIMARY};'>"
            f"{safe_body}</div></div>"
        )
        self.ai_report_stack.setCurrentWidget(self.ai_report_view)
        self.copy_report_btn.setEnabled(True)
        self._switch_page(3)

    def _copy_ai_report(self) -> None:
        """Copy the active AI Hub report text to the system clipboard."""
        text = self.ai_report_view.toPlainText().strip()
        if not text:
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
            self.status_bar.showMessage("Report copied to clipboard.", 3500)

    def run_ai_chat(self) -> None:
        """Send the chat input question to the assistant."""
        if self._ai_busy():
            self.status_bar.showMessage(
                "Please wait for the current AI request to finish.", 3000
            )
            return
        question = self.chat_input.text().strip()
        if not question:
            return
        self.chat_input.clear()
        self._send_chat_question(question)

    def _ai_busy(self) -> bool:
        return self.ai_thread is not None and self.ai_thread.isRunning()

    def _send_chat_question(self, question: str) -> None:
        if not self._check_ai_ready() or ai_features is None:
            return
        if self._ai_busy():
            self.status_bar.showMessage(
                "Please wait for the current AI request to finish.", 3000
            )
            return
        self._append_chat_message("You", question)
        df = self.df.copy()
        history = list(self._chat_history)
        self._chat_history.append({"role": "user", "content": question})
        self._run_ai_task(
            lambda: ai_features.chat_assistant(df, question, history=history),
            self._on_chat_response,
            "Thinking...",
        )

    def _on_chat_response(self, result: str) -> None:
        self._chat_history.append({"role": "assistant", "content": result})
        self._append_chat_message("Assistant", result)

    def _append_chat_message(self, sender: str, text: str) -> None:
        is_user = sender == "You"
        accent = BRAND_YELLOW if is_user else COLOR_TRANSFER
        bubble_bg = BRAND_YELLOW_TINT if is_user else BG_ELEVATED
        safe_sender = html.escape(sender)
        safe_text = html.escape(text).replace("\n", "<br>")
        self.chat_log.append(
            f"<table width='100%' cellspacing='0' cellpadding='0' style='margin: 4px 0 8px 0;'>"
            f"<tr><td style='background-color: {bubble_bg}; padding: 8px 12px; border-radius: 8px;'>"
            f"<div style='font-size: 11px; font-weight: 700; color: {accent}; margin-bottom: 3px;'>"
            f"{safe_sender}</div>"
            f"<div style='font-size: 12.5px; color: {TEXT_PRIMARY}; line-height: 1.45;'>"
            f"{safe_text}</div>"
            f"</td></tr></table>"
        )

    def _clear_chat(self) -> None:
        self._chat_history.clear()
        self.chat_log.clear()

    def run_ai_category(self) -> None:
        """Suggest a category for the quick-entry description."""
        if not self._check_ai_ready() or ai_features is None:
            return
        description = self.desc_input.text().strip()
        if not description:
            QMessageBox.information(
                self, "Missing Description", "Enter a description first."
            )
            return
        categories = list(self.categories)
        self._run_ai_task(
            lambda: ai_features.suggest_category(description, categories),
            self._apply_ai_category,
            "Suggesting category...",
        )

    def _apply_ai_category(self, category: str) -> None:
        if category:
            index = self.category_input.findText(category)
            if index >= 0:
                self.category_input.setCurrentIndex(index)
                self.status_bar.showMessage(f"Suggested category: {category}", 3000)

    def _show_ai_error(self, message: str) -> None:
        QMessageBox.warning(self, "AI Execution Note", message)

    # ------------------------------------------------------------------
    # Categories, accounts, settings, and updates
    # ------------------------------------------------------------------

    def manage_categories(self) -> None:
        """Add, rename, or remove categories."""
        counts = (
            self.df["Category"].value_counts().to_dict()
            if not self.df.empty and "Category" in self.df.columns
            else {}
        )
        current_categories = [
            name for name in self.categories if name != TRANSFER_CATEGORY
        ]
        dlg = ManageItemsDialog(
            self,
            "Manage Categories",
            "Category",
            current_categories,
            {str(k): int(v) for k, v in counts.items()},
            min_items=1,
            reserved_names=[TRANSFER_CATEGORY],
        )
        if dlg.exec():
            if dlg.renames:
                if not self.df.empty:
                    self._push_undo()
                self.df, self.settings.budgets, self.settings.monthly_budgets = (
                    rename_category_references(
                        self.df,
                        self.settings.budgets,
                        self.settings.monthly_budgets,
                        dlg.renames,
                    )
                )
                self._mark_dirty()
            budget_maps = [
                self.settings.budgets,
                *self.settings.monthly_budgets.values(),
            ]
            self.categories = [
                name for name in dlg.get_items() if name != TRANSFER_CATEGORY
            ]
            data_categories = set(
                self.df["Category"].dropna().astype(str) if not self.df.empty else []
            )
            for limits in budget_maps:
                for cat in list(limits.keys()):
                    if cat not in self.categories and cat not in data_categories:
                        limits.pop(cat, None)
            self._persist_settings()
            self.refresh_all()

    def manage_accounts(self) -> None:
        """Add, rename, or remove accounts."""
        counts: dict[str, int] = {}
        if not self.df.empty:
            for raw_name in self.df["Account"].dropna():
                name = str(raw_name).strip()
                if name and name != "nan":
                    counts[name] = counts.get(name, 0) + 1
            if "Transfer To" in self.df.columns:
                for raw_name in self.df["Transfer To"].dropna():
                    name = str(raw_name).strip()
                    if name and name != "nan":
                        counts[name] = counts.get(name, 0) + 1

        dlg = ManageItemsDialog(
            self,
            "Manage Accounts",
            "Account",
            self.accounts,
            counts,
            min_items=1,
        )
        if dlg.exec():
            if dlg.renames:
                if not self.df.empty:
                    self._push_undo()
                self.df, self.settings.account_opening_balances = (
                    rename_account_references(
                        self.df,
                        self.settings.account_opening_balances,
                        dlg.renames,
                    )
                )
                self._mark_dirty()
            self.accounts = dlg.get_items()

            # Drop balances for accounts removed from the active list only when
            # no transaction or transfer still references them.
            referenced = referenced_accounts(self.df)
            for name in list(self.settings.account_opening_balances):
                if name not in self.accounts and name not in referenced:
                    del self.settings.account_opening_balances[name]

            self._persist_settings()
            self.refresh_all()

    def open_settings(self) -> None:
        """Open application and AI settings dialog."""
        ai_cfg = ai_features.load_ai_config() if ai_features else {}
        dlg = SettingsDialog(
            self,
            self.savings_goal,
            ai_cfg,
            check_updates=self.settings.check_updates,
        )
        if dlg.exec():
            vals = dlg.values()
            self.savings_goal = vals["savings_goal"]
            self.settings.check_updates = bool(vals["check_updates"])
            settings_saved = self._persist_settings()
            ai_saved = True
            if ai_features is not None:
                if self._ai_config_write_blocked:
                    ai_saved = False
                    self.status_bar.showMessage(
                        "AI settings saving is paused because the previous "
                        "ai_config.json could not be preserved. Fix or move it, "
                        "then restart.",
                        12000,
                    )
                else:
                    try:
                        if self._cipher_key is not None:
                            ai_features.save_ai_config(
                                api_key=vals["api_key"],
                                model=vals["model"],
                                base_url=vals["base_url"],
                                cipher_key=self._cipher_key,
                            )
                        else:
                            ai_features.save_ai_config(
                                api_key=vals["api_key"],
                                model=vals["model"],
                                base_url=vals["base_url"],
                            )
                    except Exception as exc:  # noqa: BLE001 - report, do not crash
                        ai_saved = False
                        QMessageBox.warning(
                            self, "AI Settings", f"Could not save AI settings: {exc}"
                        )
            self._refresh_ai_status_ui()
            self.update_goal(self._compute_totals()[2])
            if settings_saved and ai_saved:
                self.status_bar.showMessage("Settings saved.", 3500)
            elif self._settings_write_blocked or self._ai_config_write_blocked:
                self.status_bar.showMessage(
                    "Some settings could not be saved because a damaged settings "
                    "file could not be preserved. Fix or move it, then restart.",
                    12000,
                )
            else:
                self.status_bar.showMessage("Some settings could not be saved.", 5000)

    def _refresh_security_ui(self) -> None:
        """Update lock menu state to reflect whether App Lock is configured."""
        enabled = is_lock_enabled(self._security_config_path())
        if hasattr(self, "lock_action"):
            self.lock_action.setEnabled(enabled)
            self.lock_action.setVisible(enabled)

    def _handle_lock_shortcut(self) -> None:
        if is_lock_enabled(self._security_config_path()):
            self.lock_app()
        else:
            self.open_security_settings()

    def _rekey_backups(
        self, old_key: bytes | None, new_key: bytes | None
    ) -> list[str]:
        """Re-encrypt or decrypt existing backup CSVs when the key changes."""
        failed: list[str] = []
        for path in list_backups(BACKUP_DIR):
            try:
                if self._file_matches_key(path, new_key):
                    continue
                try:
                    plain = read_protected_bytes(path, old_key)
                except Exception:  # noqa: BLE001 - retry with the target key
                    # A retry may already have re-keyed this backup.
                    plain = read_protected_bytes(path, new_key)
                write_protected_bytes(path, plain, new_key)
            except Exception:  # noqa: BLE001 - report failed files to caller
                failed.append(path)
        return failed

    def _rollback_security_change(
        self, old_key: bytes | None, new_key: bytes | None
    ) -> bool:
        """Best-effort restore of protected files after a failed re-key."""
        restored = True
        try:
            if (
                os.path.exists(AUTOSAVE_PATH) or not self.df.empty
            ) and not self._file_matches_key(AUTOSAVE_PATH, old_key):
                self._write_ledger_with_key(old_key)
        except Exception:  # noqa: BLE001 - report the failure to the caller
            restored = False
        if not self._file_matches_key(self._settings_path(), old_key) and not (
            self._persist_settings(key=old_key)
        ):
            restored = False
        if ai_features is not None:
            try:
                self._rewrite_protected_file(ai_features.CONFIG_PATH, new_key, old_key)
            except Exception:  # noqa: BLE001 - report the failure to the caller
                restored = False
        if self._rekey_backups(new_key, old_key):
            restored = False
        return restored

    def _security_recovery_advice(
        self,
        old_key: bytes | None,
        new_key: bytes | None,
        *,
        lock_enabled: bool,
        has_journal: bool,
    ) -> str:
        """Describe which password can still open the ledger after a failed change."""
        ledger_present = self._ledger_has_content()
        old_opens = (
            ledger_present
            and lock_enabled
            and self._ledger_readable_with_key(old_key)
        )
        new_opens = (
            ledger_present
            and has_journal
            and self._ledger_readable_with_key(new_key)
        )
        if not ledger_present:
            if lock_enabled:
                advice = (
                    "The ledger was not written, so your previous password still "
                    "opens the app. Restart and enter your previous password."
                )
                if has_journal:
                    advice += (
                        " If the app asks for the new password while finishing the "
                        "change, enter the new password you were setting."
                    )
                return advice
            if has_journal:
                return (
                    "The ledger was not written. Restart and enter the new password "
                    "you were setting to finish enabling App Lock."
                )
            return (
                "App Lock was not enabled, so restart the app to open your data "
                "without a password."
            )
        if old_opens and new_opens:
            return (
                "Both your previous and new passwords open the ledger. Restart "
                "and enter either one."
            )
        if old_opens:
            advice = (
                "Your previous password still opens the ledger. Restart and enter "
                "your previous password."
            )
            if has_journal:
                advice += (
                    " If the app asks for the new password to finish moving "
                    "remaining files, enter the new password you were setting."
                )
            return advice
        if new_opens:
            return (
                "Only the new password opens the ledger now. Restart and enter the "
                "new password you were setting to finish recovery."
            )
        if not lock_enabled and not has_journal:
            return (
                "App Lock was not enabled, so restart the app to open your data "
                "without a password."
            )
        return (
            "The ledger could not be opened with either password. Keep the app "
            "open, copy your data if possible, and do not delete the recovery "
            "file or any backups."
        )

    def open_security_settings(self) -> None:
        """Configure, change, or remove the local password/PIN and encryption."""
        sec_path = self._security_config_path()
        sec_res = load_security_config(sec_path)
        locked = bool(sec_res.config) and sec_res.error is None
        encrypt_active = bool(sec_res.config.get("encrypt_at_rest", False))
        dlg = SecurityDialog(
            self,
            lock_enabled=locked,
            encrypt_at_rest=encrypt_active,
            verify_fn=lambda pw: verify_password(pw, path=sec_path),
        )
        if not dlg.exec():
            return

        vals = dlg.values()
        action = vals["action"]
        old_key = self._cipher_key

        ai_cfg: dict[str, str] | None = None
        ai_exists = False
        if ai_features is not None and not self._ai_config_write_blocked:
            ai_exists = os.path.exists(ai_features.CONFIG_PATH)
            if ai_exists:
                ai_cfg = ai_features.load_ai_config()

        if action in ("enable", "change"):
            encrypt_at_rest = bool(vals["encrypt_at_rest"])
            try:
                new_cfg, new_key = build_password_config(
                    vals["new_password"], encrypt_at_rest=encrypt_at_rest
                )
            except Exception as exc:  # noqa: BLE001
                QMessageBox.critical(self, "Security Error", str(exc))
                return

            # When encryption is enabled, the new key must be recoverable
            # before any file is rewritten with it. The journal also carries
            # the old key wrapped under the new key so a crash midway can be
            # completed without asking for both passwords.
            journal_path: str | None = None
            if new_key is not None:
                journal = dict(new_cfg)
                if old_key is not None:
                    journal["wrapped_old_key"] = wrap_key(old_key, new_key)
                try:
                    write_pending_security_config(journal, sec_path)
                except Exception as exc:  # noqa: BLE001
                    QMessageBox.critical(
                        self,
                        "Security Change Failed",
                        "The recovery file for the new password could not be "
                        f"written, so nothing was changed.\n\nError: {exc}",
                    )
                    return
                journal_path = pending_security_config_path(sec_path)

            try:
                # Write the ledger first: it is the only irreplaceable file.
                if os.path.exists(AUTOSAVE_PATH) or not self.df.empty:
                    self._write_ledger_with_key(new_key)
                if not self._persist_settings(key=new_key):
                    raise RuntimeError(
                        "The settings file could not be written with the new key."
                    )
                if ai_features is not None and ai_exists and ai_cfg is not None:
                    ai_features.save_ai_config(
                        api_key=ai_cfg["api_key"],
                        model=ai_cfg["model"],
                        base_url=ai_cfg["base_url"],
                        cipher_key=new_key,
                    )
                failed_backups = self._rekey_backups(old_key, new_key)
                if failed_backups:
                    names = ", ".join(
                        os.path.basename(path) for path in failed_backups[:5]
                    )
                    raise RuntimeError(
                        "These backups could not be re-encrypted: "
                        f"{names}. Move or delete them and try again."
                    )
                # Commit last: the old security.json stays valid until every
                # protected file has been rewritten.
                write_security_config(new_cfg, sec_path)
            except Exception as exc:  # noqa: BLE001
                restored = self._rollback_security_change(old_key, new_key)
                if restored and journal_path is not None:
                    clear_pending_security_config(sec_path)
                if restored:
                    message = (
                        "The App Lock change could not be completed, so your "
                        "previous password and files were kept."
                    )
                else:
                    message = (
                        "The App Lock change could not be completed, and the "
                        "rollback was incomplete. "
                        + self._security_recovery_advice(
                            old_key,
                            new_key,
                            lock_enabled=locked,
                            has_journal=journal_path is not None,
                        )
                    )
                    if journal_path is not None:
                        message += f"\n\nRecovery file: {journal_path}"
                QMessageBox.critical(
                    self,
                    "Security Change Failed",
                    f"{message}\n\nError: {exc}",
                )
                return

            if journal_path is not None:
                clear_pending_security_config(sec_path)
            self._cipher_key = new_key
            if ai_features is not None:
                ai_features.set_session_key(new_key)
            self._refresh_security_ui()
            enc_label = (
                "with encryption" if new_key is not None else "without encryption"
            )
            msg = (
                f"App Lock {'enabled' if action == 'enable' else 'updated'} "
                f"({enc_label})."
            )
            self.status_bar.showMessage(msg, 5000)

        elif action == "disable":
            try:
                if os.path.exists(AUTOSAVE_PATH) or not self.df.empty:
                    self._write_ledger_with_key(None)
                if not self._persist_settings(key=None):
                    raise RuntimeError(
                        "The settings file could not be written without encryption."
                    )
                if ai_features is not None and ai_exists and ai_cfg is not None:
                    ai_features.save_ai_config(
                        api_key=ai_cfg["api_key"],
                        model=ai_cfg["model"],
                        base_url=ai_cfg["base_url"],
                        cipher_key=None,
                    )
                failed_backups = self._rekey_backups(old_key, None)
                if failed_backups:
                    names = ", ".join(
                        os.path.basename(path) for path in failed_backups[:5]
                    )
                    raise RuntimeError(
                        "These backups could not be decrypted: "
                        f"{names}. Move or delete them and try again."
                    )
                # Only remove the key once every protected file is plaintext.
                remove_password_config(sec_path)
            except Exception as exc:  # noqa: BLE001
                restored = self._rollback_security_change(old_key, None)
                message = "App Lock could not be disabled, so it is still active."
                if not restored:
                    message += (
                        "\n\nSome files could not be restored to encrypted "
                        "form. Do not delete security.json; restart the app "
                        "and retry."
                    )
                QMessageBox.critical(
                    self, "Security Change Failed", f"{message}\n\nError: {exc}"
                )
                return

            self._cipher_key = None
            if ai_features is not None:
                ai_features.set_session_key(None)
            self._refresh_security_ui()
            self.status_bar.showMessage("App Lock disabled.", 5000)

    def lock_app(self) -> None:
        """Flush data, hide the window, and require unlock before resuming."""
        sec_path = self._security_config_path()
        if not is_lock_enabled(sec_path):
            self.open_security_settings()
            return
        self.autosave()
        self._persist_settings(show_message=False)
        # Stop a pending autosave before dropping the key: if the save above
        # failed, a timer firing while locked must not write plaintext over the
        # encrypted ledger.
        self._autosave_timer.stop()
        self._cipher_key = None
        if ai_features is not None:
            ai_features.set_session_key(None)
        self.hide()

        dlg = LoginDialog(
            None,
            verify_fn=lambda pw: verify_password(pw, path=sec_path),
            cancel_label="Quit",
        )
        if dlg.exec():
            self._cipher_key = dlg.cipher_key
            if ai_features is not None:
                ai_features.set_session_key(self._cipher_key)
            self.show()
            self.raise_()
            self.activateWindow()
            self.status_bar.showMessage("Unlocked.", 3000)
        else:
            self._startup_cancelled = True
            self.close()

    def sync_categories_accounts_from_data(self) -> None:
        """Add categories and accounts discovered in loaded data."""
        changed = False
        if TRANSFER_CATEGORY in self.categories:
            self.categories = [
                name for name in self.categories if name != TRANSFER_CATEGORY
            ]
            changed = True

        if not self.df.empty:
            if "Category" in self.df.columns:
                for name in sorted(set(self.df["Category"].dropna().astype(str))):
                    if (
                        name
                        and name != TRANSFER_CATEGORY
                        and name not in self.categories
                    ):
                        self.categories.append(name)
                        changed = True
            new_accounts: set[str] = set()
            if "Account" in self.df.columns:
                new_accounts.update(self.df["Account"].dropna().astype(str))
            if "Transfer To" in self.df.columns:
                new_accounts.update(self.df["Transfer To"].dropna().astype(str))
            for name in sorted(new_accounts):
                if name and name != "nan" and name not in self.accounts:
                    self.accounts.append(name)
                    changed = True

        if changed:
            self._persist_settings()

    def check_for_updates_async(self) -> None:
        """Check for a newer release in the background, when enabled."""
        if not self.settings.check_updates:
            return
        threading.Thread(
            target=self._check_for_updates_worker,
            name="update-check",
            daemon=True,
        ).start()

    def _check_for_updates_worker(self) -> None:
        try:
            request = urllib.request.Request(
                UPDATE_URL,
                headers={"User-Agent": f"FinanceTracker/{APP_VERSION}"},
            )
            with urllib.request.urlopen(request, timeout=UPDATE_TIMEOUT_SEC) as response:
                payload = json.loads(response.read().decode("utf-8"))
            if not isinstance(payload, dict):
                return
            latest = str(payload.get("version", "")).strip()
            if latest and self.is_newer_version(latest, APP_VERSION):
                self.update_available.emit(latest)
        except Exception:  # noqa: BLE001 - update checks are best-effort
            return

    def _show_update_available(self, latest: str) -> None:
        self.status_bar.showMessage(f"Update available: v{latest}", 10000)

    @staticmethod
    def normalize_version(version: str) -> tuple[int, ...]:
        """Convert a dotted version string into numeric components."""
        parts = []
        for part in str(version).strip().split("."):
            digits = "".join(character for character in part if character.isdigit())
            parts.append(int(digits) if digits else 0)
        return tuple(parts)

    @staticmethod
    def is_newer_version(candidate: str, current: str) -> bool:
        """Compare two dotted versions, padding missing components with zero."""
        candidate_parts = FinanceApp.normalize_version(candidate)
        current_parts = FinanceApp.normalize_version(current)
        width = max(len(candidate_parts), len(current_parts))
        candidate_parts += (0,) * (width - len(candidate_parts))
        current_parts += (0,) * (width - len(current_parts))
        return candidate_parts > current_parts

    def showEvent(self, event) -> None:
        """Restore the saved window state, fitting smaller laptop screens."""
        if getattr(self, "_startup_cancelled", False):
            return
        super().showEvent(event)
        if self._initial_window_sized:
            return
        self._initial_window_sized = True
        if self.settings.window_maximized:
            self.showMaximized()
            return
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        available = screen.availableGeometry()
        if (
            self.width() > available.width()
            or self.height() > available.height()
            or available.width() < 1400
            or available.height() < 900
        ):
            self.showMaximized()

    def _remember_window_state(self) -> None:
        """Capture the current window size so the next launch restores it."""
        if self.isMaximized() or self.isFullScreen():
            self.settings.window_maximized = True
            normal = self.normalGeometry()
            if normal.isValid():
                self.settings.window_width = max(normal.width(), 1080)
                self.settings.window_height = max(normal.height(), 700)
        else:
            self.settings.window_maximized = False
            self.settings.window_width = max(self.width(), 1080)
            self.settings.window_height = max(self.height(), 700)

    def closeEvent(self, event: QCloseEvent | None) -> None:
        """Flush pending changes and cleanly stop background AI threads."""
        if event is None:
            return
        if getattr(self, "_startup_cancelled", False):
            self._cipher_key = None
            if ai_features is not None:
                ai_features.set_session_key(None)
            super().closeEvent(event)
            return
        self._remember_window_state()
        data_saved = self.autosave()
        settings_saved = self._persist_settings(show_message=False)
        if not data_saved or not settings_saved:
            reply = QMessageBox.question(
                self,
                "Unsaved Changes",
                "Some changes could not be saved. Close without saving them?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        self._cipher_key = None
        if ai_features is not None:
            ai_features.set_session_key(None)
        thread = self.ai_thread
        if thread is not None and thread.isRunning():
            thread.quit()
            thread.wait(3000)
        super().closeEvent(event)


def _error_log_path() -> str:
    """Return the user-data error log path used by the exception hook."""
    return os.path.join(os.path.dirname(AUTOSAVE_PATH), "error.log")


def _install_exception_hook() -> None:
    """Log uncaught exceptions and show one dialog instead of aborting silently."""
    showing = False

    def handle(exc_type, exc_value, exc_tb) -> None:
        nonlocal showing
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return

        details = "".join(
            traceback.format_exception(exc_type, exc_value, exc_tb)
        )
        log_path = _error_log_path()
        try:
            parent = os.path.dirname(log_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as handle_file:
                handle_file.write(
                    f"\n[{datetime.now():%Y-%m-%d %H:%M:%S}]\n{details}"
                )
        except OSError:
            log_path = ""

        if showing:
            return
        showing = True
        try:
            if log_path:
                message = (
                    "An unexpected error occurred. Details were written to:\n"
                    f"{log_path}\n\n{exc_type.__name__}: {exc_value}"
                )
            else:
                message = (
                    "An unexpected error occurred, and the error log could not "
                    f"be written.\n\n{exc_type.__name__}: {exc_value}"
                )
            QMessageBox.critical(None, "Unexpected Error", message)
        finally:
            showing = False

    sys.excepthook = handle


if __name__ == "__main__":
    app = QApplication(sys.argv)
    _install_exception_hook()
    window = FinanceApp()
    if window._startup_cancelled:
        sys.exit(0)
    window.show()
    sys.exit(app.exec())
