"""Modal dialogs for transaction editing, list management, and app settings."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import pandas as pd
import qtawesome as qta
from PyQt6.QtCore import QDate, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ai_features import DEFAULT_MODEL
from models import (
    DEFAULT_CATEGORY,
    LOGO_MARK_PATH,
    LOGO_PATH,
    TRANSACTION_TYPES,
    TRANSFER_CATEGORY,
    format_currency,
    normalize_base_url,
    parse_amount,
)
from security import MIN_PASSWORD_LENGTH, is_encryption_available, verify_password
from theme import (
    BORDER_SUBTLE,
    BRAND_YELLOW,
    BRAND_YELLOW_BORDER,
    BRAND_YELLOW_TINT,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)


def _style_dialog_buttons(buttons: QDialogButtonBox) -> None:
    """Make dismissal visually secondary to the dialog's primary action."""
    cancel = buttons.button(QDialogButtonBox.StandardButton.Cancel)
    if cancel is not None:
        cancel.setProperty("secondary", "true")
        style = cancel.style()
        if style is not None:
            style.unpolish(cancel)
            style.polish(cancel)


_ACTIVE_SUGGESTION_WORKERS: set[_SuggestionWorker] = set()


class _SuggestionWorker(QThread):
    """Run an AI categorization request without freezing the dialog."""

    finished_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(
        self,
        suggest_fn: Callable[[str, list[str]], str | None],
        description: str,
        categories: list[str],
    ) -> None:
        super().__init__()
        self._suggest_fn = suggest_fn
        self._description = description
        self._categories = list(categories)

    def run(self) -> None:
        try:
            result = self._suggest_fn(self._description, self._categories)
            self.finished_signal.emit(str(result or ""))
        except Exception as exc:  # noqa: BLE001 - reported in the dialog
            self.error_signal.emit(str(exc))


class TransactionDialog(QDialog):
    """Dialog for adding or editing a single transaction."""

    def __init__(
        self,
        parent: QWidget | None,
        categories: list[str],
        accounts: list[str],
        initial: dict[str, Any] | None = None,
        suggest_fn: Callable[[str, list[str]], str | None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit Transaction" if initial else "Add Transaction")
        self.setMinimumWidth(470)
        self._categories = list(categories)
        self._accounts = list(accounts)
        self._suggest_fn = suggest_fn
        self._suggest_thread: _SuggestionWorker | None = None
        self._dialog_closed = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)
        form = QFormLayout()
        form.setSpacing(12)

        self.date_input = QDateEdit()
        self.date_input.setCalendarPopup(True)
        self.date_input.setDisplayFormat("yyyy-MM-dd")

        self.type_input = QComboBox()
        self.type_input.addItems(list(TRANSACTION_TYPES))

        self.category_input = QComboBox()
        self.category_input.addItems(self._categories)

        self.to_account_input = QComboBox()
        self.to_account_input.addItems(self._accounts)

        self.category_label = QLabel("Category:")
        self.category_field = QStackedWidget()
        self.category_field.addWidget(self.category_input)
        self.category_field.addWidget(self.to_account_input)

        self.account_input = QComboBox()
        self.account_input.addItems(self._accounts)

        self.amount_input = QLineEdit()
        self.amount_input.setPlaceholderText("0.00")

        self.desc_input = QLineEdit()
        self.desc_input.setPlaceholderText("Description (optional)")

        desc_row = QHBoxLayout()
        desc_row.addWidget(self.desc_input, stretch=1)
        self.suggest_btn: QPushButton | None = None
        if suggest_fn is not None:
            self.suggest_btn = QPushButton(" Auto")
            self.suggest_btn.setProperty("aiAccent", "true")
            self.suggest_btn.setIcon(qta.icon("fa5s.magic", color=BRAND_YELLOW))
            self.suggest_btn.clicked.connect(self._apply_suggestion)
            desc_row.addWidget(self.suggest_btn)

        form.addRow("Date:", self.date_input)
        form.addRow("Type:", self.type_input)
        form.addRow(self.category_label, self.category_field)
        form.addRow("Account:", self.account_input)
        form.addRow("Amount ($):", self.amount_input)
        form.addRow("Description:", desc_row)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        _style_dialog_buttons(buttons)
        layout.addWidget(buttons)

        self.type_input.currentTextChanged.connect(self._on_type_changed)
        self.account_input.currentTextChanged.connect(self._ensure_distinct_accounts)

        if initial:
            raw_date = initial.get("Date")
            dt = (
                pd.to_datetime(str(raw_date), errors="coerce")
                if raw_date is not None
                else pd.NaT
            )
            if pd.notna(dt):
                self.date_input.setDate(QDate(dt.year, dt.month, dt.day))
            else:
                self.date_input.setDate(QDate.currentDate())
            self._select_combo(self.account_input, str(initial.get("Account", "")))
            self._select_combo(self.type_input, str(initial.get("Type", "Expense")))
            self._select_combo(
                self.category_input, str(initial.get("Category", DEFAULT_CATEGORY))
            )
            self._select_combo(
                self.to_account_input, str(initial.get("Transfer To", ""))
            )
            amt = initial.get("Amount")
            if amt is not None:
                self.amount_input.setText(f"{float(amt):.2f}")
            self.desc_input.setText(str(initial.get("Description", "")))
        else:
            self.date_input.setDate(QDate.currentDate())

        self._on_type_changed()

    @staticmethod
    def _select_combo(combo: QComboBox, value: str) -> None:
        idx = combo.findText(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)
        elif value.strip():
            combo.addItem(value.strip())
            combo.setCurrentText(value.strip())

    def _on_type_changed(self) -> None:
        """Swap the category field for a destination account on transfers."""
        is_transfer = self.type_input.currentText() == TRANSFER_CATEGORY
        self.category_field.setCurrentWidget(
            self.to_account_input if is_transfer else self.category_input
        )
        self.category_label.setText("To account:" if is_transfer else "Category:")
        if self.suggest_btn is not None:
            self.suggest_btn.setVisible(not is_transfer)
        if is_transfer:
            self._ensure_distinct_accounts()

    def _ensure_distinct_accounts(self) -> None:
        """Keep the destination away from the source when a transfer is selected."""
        if self.type_input.currentText() != TRANSFER_CATEGORY:
            return
        if self.to_account_input.count() < 2:
            return
        if self.to_account_input.currentText() != self.account_input.currentText():
            return
        next_index = (self.account_input.currentIndex() + 1) % self.to_account_input.count()
        self.to_account_input.setCurrentIndex(next_index)

    def _apply_suggestion(self) -> None:
        if self._suggest_fn is None or self.type_input.currentText() == TRANSFER_CATEGORY:
            return
        if self.suggest_btn is None:
            return
        if self._suggest_thread is not None and self._suggest_thread.isRunning():
            return
        desc = self.desc_input.text().strip()
        if not desc:
            QMessageBox.information(self, "Missing Description", "Enter a description first.")
            return

        self.suggest_btn.setEnabled(False)
        self.suggest_btn.setText(" Thinking…")
        worker = _SuggestionWorker(self._suggest_fn, desc, self._categories)
        app = QApplication.instance()
        if app is not None:
            worker.setParent(app)
        worker.finished_signal.connect(self._on_suggestion_ready)
        worker.error_signal.connect(self._on_suggestion_error)
        worker.finished.connect(lambda w=worker: _ACTIVE_SUGGESTION_WORKERS.discard(w))
        worker.finished.connect(worker.deleteLater)
        self._suggest_thread = worker
        _ACTIVE_SUGGESTION_WORKERS.add(worker)
        worker.start()

    def done(self, result: int) -> None:
        self._dialog_closed = True
        super().done(result)

    def _finish_suggestion(self) -> None:
        if self.suggest_btn is not None:
            self.suggest_btn.setEnabled(True)
            self.suggest_btn.setText(" Auto")
        self._suggest_thread = None

    def _on_suggestion_ready(self, category: str) -> None:
        self._finish_suggestion()
        if self._dialog_closed:
            return
        if category and self.type_input.currentText() != TRANSFER_CATEGORY:
            self._select_combo(self.category_input, category)

    def _on_suggestion_error(self, message: str) -> None:
        self._finish_suggestion()
        if self._dialog_closed:
            return
        QMessageBox.warning(
            self, "Auto-Tag", f"Could not suggest a category: {message}"
        )

    def _on_accept(self) -> None:
        amt = parse_amount(self.amount_input.text())
        if amt is None or amt <= 0:
            QMessageBox.warning(self, "Invalid Amount", "Amount must be a positive number.")
            self.amount_input.setFocus()
            self.amount_input.selectAll()
            return
        if self.type_input.currentText() == TRANSFER_CATEGORY:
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
        self.accept()

    def get_transaction(self) -> dict[str, Any]:
        """Return the validated transaction dictionary."""
        is_transfer = self.type_input.currentText() == TRANSFER_CATEGORY
        amt = parse_amount(self.amount_input.text())
        return {
            "Date": pd.Timestamp(self.date_input.date().toPyDate()),
            "Type": self.type_input.currentText(),
            "Category": TRANSFER_CATEGORY if is_transfer else self.category_input.currentText(),
            "Account": self.account_input.currentText(),
            "Transfer To": self.to_account_input.currentText() if is_transfer else "",
            "Amount": float(amt if amt is not None else 0.0),
            "Description": self.desc_input.text().strip(),
        }


class ManageItemsDialog(QDialog):
    """Dialog to add, rename, and remove categories or accounts."""

    def __init__(
        self,
        parent: QWidget | None,
        title: str,
        noun: str,
        items: list[str],
        usage_counts: dict[str, int],
        min_items: int = 1,
        reserved_names: list[str] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(440, 440)
        self._noun = noun
        self._items = list(items)
        self._usage_counts = dict(usage_counts)
        self._min_items = min_items
        self._reserved = {
            name.strip().lower() for name in (reserved_names or []) if name.strip()
        }
        self.renames: dict[str, str] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)
        plural = "categories" if noun.lower() == "category" else f"{noun.lower()}s"
        hint = QLabel(f"Add, rename, or remove {plural}. Renaming updates existing transactions.")
        hint.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self.list_widget = QListWidget()
        self.list_widget.setMinimumHeight(260)
        self.list_widget.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        layout.addWidget(self.list_widget, stretch=1)

        add_row = QHBoxLayout()
        self.new_input = QLineEdit()
        self.new_input.setPlaceholderText(f"New {noun.lower()} name...")
        self.new_input.returnPressed.connect(self._add_item)
        add_btn = QPushButton("Add")
        add_btn.setProperty("secondary", "true")
        add_btn.clicked.connect(self._add_item)
        add_row.addWidget(self.new_input, stretch=1)
        add_row.addWidget(add_btn)
        layout.addLayout(add_row)

        action_row = QHBoxLayout()
        self.rename_btn = QPushButton("Rename Selected")
        self.rename_btn.setProperty("secondary", "true")
        self.rename_btn.clicked.connect(self._rename_selected)

        self.remove_btn = QPushButton("Remove Selected")
        self.remove_btn.setProperty("danger", "true")
        self.remove_btn.clicked.connect(self._remove_selected)

        action_row.addWidget(self.rename_btn)
        action_row.addWidget(self.remove_btn)
        action_row.addStretch()
        layout.addLayout(action_row)

        self.list_widget.currentItemChanged.connect(self._update_action_state)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        _style_dialog_buttons(buttons)
        layout.addWidget(buttons)

        self._refresh_list()

    def _refresh_list(self) -> None:
        self.list_widget.clear()
        for item in self._items:
            count = self._usage_counts.get(item, 0)
            label = f"{item}  ({count} tx)" if count else item
            list_item = QListWidgetItem(label)
            list_item.setData(256, item)
            list_item.setToolTip(label)
            self.list_widget.addItem(list_item)
        if self.list_widget.count():
            self.list_widget.setCurrentRow(0)
        self._update_action_state()

    def _update_action_state(self) -> None:
        has_selection = self.list_widget.currentItem() is not None
        self.rename_btn.setEnabled(has_selection)
        self.remove_btn.setEnabled(
            has_selection and len(self._items) > self._min_items
        )

    def _add_item(self) -> None:
        name = self.new_input.text().strip()
        if not name:
            return
        if name.lower() in self._reserved:
            QMessageBox.information(
                self, "Reserved Name", f"'{name}' is reserved by the application."
            )
            return
        if any(existing.lower() == name.lower() for existing in self._items):
            QMessageBox.information(self, "Already Exists", f"'{name}' already exists.")
            return
        self._items.append(name)
        self.new_input.clear()
        self._refresh_list()

    def _rename_selected(self) -> None:
        current = self.list_widget.currentItem()
        if current is None:
            return
        old_name = str(current.data(256))
        new_name, ok = QInputDialog.getText(
            self, f"Rename {self._noun}", "New name:", text=old_name
        )
        new_name = new_name.strip()
        if not ok or not new_name or new_name == old_name:
            return
        if new_name.lower() in self._reserved:
            QMessageBox.information(
                self, "Reserved Name", f"'{new_name}' is reserved by the application."
            )
            return
        if any(existing.lower() == new_name.lower() for existing in self._items):
            QMessageBox.warning(self, "Duplicate", f"'{new_name}' already exists.")
            return

        idx = self._items.index(old_name)
        self._items[idx] = new_name
        self._usage_counts[new_name] = self._usage_counts.pop(old_name, 0)

        # Chain renames back to original key if renamed multiple times in one dialog
        original_key = next((k for k, v in self.renames.items() if v == old_name), None)
        if original_key is not None:
            self.renames[original_key] = new_name
        else:
            self.renames[old_name] = new_name

        self._refresh_list()

    def _remove_selected(self) -> None:
        current = self.list_widget.currentItem()
        if current is None:
            return
        if len(self._items) <= self._min_items:
            QMessageBox.information(
                self, "Cannot Remove", f"At least {self._min_items} {self._noun.lower()} is required."
            )
            return
        name = str(current.data(256))
        count = self._usage_counts.get(name, 0)
        if count > 0:
            reply = QMessageBox.question(
                self,
                "Confirm Removal",
                f"'{name}' is used by {count} transaction(s). Remove from the active list anyway?",
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        self._items.remove(name)
        self._refresh_list()

    def get_items(self) -> list[str]:
        return list(self._items)


class OpeningBalancesDialog(QDialog):
    """Dialog for setting each account's starting balance."""

    def __init__(
        self,
        parent: QWidget | None,
        accounts: list[str],
        balances: dict[str, float],
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Opening Balances")
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)
        hint = QLabel(
            "Set what each account held before your first recorded transaction. "
            "Opening balances are not income and do not affect budgets."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {TEXT_SECONDARY}; font-size: 12px;")
        layout.addWidget(hint)

        form = QFormLayout()
        form.setSpacing(12)
        self._inputs: dict[str, QDoubleSpinBox] = {}
        for account in accounts:
            spin = QDoubleSpinBox()
            spin.setRange(-1_000_000_000.0, 1_000_000_000.0)
            spin.setDecimals(2)
            spin.setGroupSeparatorShown(True)
            try:
                initial = float(balances.get(account, 0.0))
            except (TypeError, ValueError):
                initial = 0.0
            spin.setValue(initial)
            spin.valueChanged.connect(self._update_total)
            form.addRow(f"{account} ($):", spin)
            self._inputs[account] = spin
        layout.addLayout(form)

        self.total_label = QLabel()
        self.total_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.total_label.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-size: 12.5px; font-weight: 600; "
            f"padding-top: 6px; border-top: 1px solid {BORDER_SUBTLE};"
        )
        layout.addWidget(self.total_label)
        self._update_total()

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        _style_dialog_buttons(buttons)
        layout.addWidget(buttons)

    def _update_total(self) -> None:
        total = sum(spin.value() for spin in self._inputs.values())
        self.total_label.setText(f"Total opening balance: {format_currency(total)}")

    def values(self) -> dict[str, float]:
        """Return the edited opening balance for every configured account."""
        return {account: spin.value() for account, spin in self._inputs.items()}


class SettingsDialog(QDialog):
    """Dialog for savings goal and AI configuration."""

    def __init__(
        self,
        parent: QWidget | None,
        savings_goal: float,
        ai_config: dict[str, str],
        check_updates: bool = True,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Application Settings")
        self.setMinimumWidth(500)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)
        form = QFormLayout()
        form.setSpacing(12)

        section_style = (
            f"font-weight: 700; color: {TEXT_PRIMARY}; font-size: 12.5px; "
            f"padding-top: 10px; border-top: 1px solid {BORDER_SUBTLE};"
        )

        self.goal_spin = QDoubleSpinBox()
        self.goal_spin.setRange(1.0, 1_000_000_000.0)
        self.goal_spin.setDecimals(2)
        self.goal_spin.setPrefix("$")
        self.goal_spin.setValue(savings_goal)

        self.check_updates_box = QCheckBox("Check for updates at startup")
        self.check_updates_box.setChecked(check_updates)
        self.check_updates_box.setToolTip(
            "Downloads a small version file from GitHub at startup. "
            "No transaction data is sent. Turn this off for a fully offline app."
        )

        self.api_key_input = QLineEdit()
        self.api_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_input.setPlaceholderText("AIza... (optional)")
        self.api_key_input.setToolTip(
            "Enter a Google Gemini API key, or leave empty to use the built-in offline analytics engine."
        )
        self.api_key_input.setText(ai_config.get("api_key", ""))

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.addItems(
            [
                DEFAULT_MODEL,
                "gemini-4-hydrogen",
                "gemini-3.8-flash",
                "gemini-3.5-flash-lite",
            ]
        )
        current_model = str(ai_config.get("model", "")).strip()
        if not current_model:
            current_model = DEFAULT_MODEL
        self.model_combo.setCurrentText(current_model)

        self.base_url_input = QLineEdit()
        self.base_url_input.setPlaceholderText("Optional API base URL")
        self.base_url_input.setToolTip(
            "Only needed for custom Gemini API proxies or local endpoints. "
            "Use https:// for remote hosts; http:// is allowed only for localhost."
        )
        self.base_url_input.setText(ai_config.get("base_url", ""))

        form.addRow("Savings Goal:", self.goal_spin)
        form.addRow("Updates:", self.check_updates_box)

        ai_section = QLabel("AI assistant (optional)")
        ai_section.setStyleSheet(section_style)
        form.addRow(ai_section)

        form.addRow("Gemini API Key:", self.api_key_input)
        form.addRow("AI Model:", self.model_combo)
        form.addRow("Custom Base URL:", self.base_url_input)
        layout.addLayout(form)

        base_url_hint = QLabel(
            "Use https:// for remote endpoints; http:// is allowed only for localhost."
        )
        base_url_hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11.5px;")
        layout.addWidget(base_url_hint)

        hint = QLabel("Leave the API key empty to use the offline analytics engine.")
        hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11.5px;")
        layout.addWidget(hint)

        note = QLabel("AI settings are saved to ai_config.json in your user data folder.")
        note.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11.5px;")
        layout.addWidget(note)

        privacy = QLabel(
            "Local-first: your ledger stays on this computer. When online AI is "
            "enabled, a summary of the requested transactions is sent to the "
            "endpoint you configure. The offline engine sends nothing. The API "
            "key is stored unencrypted in ai_config.json."
        )
        privacy.setWordWrap(True)
        privacy.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11.5px;")
        layout.addWidget(privacy)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        _style_dialog_buttons(buttons)
        layout.addWidget(buttons)

    def accept(self) -> None:
        """Validate the optional base URL before closing the dialog."""
        try:
            normalize_base_url(self.base_url_input.text())
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid Base URL", str(exc))
            self.base_url_input.setFocus()
            return
        super().accept()

    def values(self) -> dict[str, Any]:
        return {
            "savings_goal": float(self.goal_spin.value()),
            "check_updates": self.check_updates_box.isChecked(),
            "api_key": self.api_key_input.text().strip(),
            "model": self.model_combo.currentText().strip() or DEFAULT_MODEL,
            "base_url": self.base_url_input.text().strip(),
        }


class LoginDialog(QDialog):
    """Modal unlock prompt shown at startup or when locking the app."""

    def __init__(
        self,
        parent: QWidget | None = None,
        verify_fn: Callable[[str], tuple[bool, bytes | None]] | None = None,
        cancel_label: str = "Quit",
        subtitle: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Unlock Finance Tracker")
        self.setMinimumWidth(410)
        self._verify_fn = verify_fn or verify_password
        self._failed_attempts = 0
        self._cooldown_remaining = 0
        self.cipher_key: bytes | None = None

        self._cooldown_timer = QTimer(self)
        self._cooldown_timer.setInterval(1000)
        self._cooldown_timer.timeout.connect(self._tick_cooldown)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(14)

        header = QHBoxLayout()
        header.setSpacing(12)
        logo = QLabel()
        mark_path = LOGO_MARK_PATH if os.path.exists(LOGO_MARK_PATH) else LOGO_PATH
        if os.path.exists(mark_path):
            logo.setPixmap(
                QPixmap(mark_path).scaled(
                    38,
                    38,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        header.addWidget(logo)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title = QLabel("Unlock Finance Tracker")
        title.setStyleSheet(
            f"font-size: 17px; font-weight: 700; color: {TEXT_PRIMARY};"
        )
        subtitle_lbl = QLabel(
            subtitle or "Enter your password or PIN to access your ledger."
        )
        subtitle_lbl.setStyleSheet(f"font-size: 12px; color: {TEXT_SECONDARY};")
        subtitle_lbl.setWordWrap(True)
        title_col.addWidget(title)
        title_col.addWidget(subtitle_lbl)
        header.addLayout(title_col, stretch=1)
        layout.addLayout(header)

        self.password_input = QLineEdit()
        self.password_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.password_input.setPlaceholderText("Password or PIN")
        self.password_input.returnPressed.connect(self._attempt_unlock)
        layout.addWidget(self.password_input)

        self.show_chk = QCheckBox("Show password")
        self.show_chk.toggled.connect(
            lambda checked: self.password_input.setEchoMode(
                QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
            )
        )
        layout.addWidget(self.show_chk)

        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        self.error_label.setVisible(False)
        self.error_label.setStyleSheet(
            f"background: {BRAND_YELLOW_TINT}; border: 1px solid {BRAND_YELLOW_BORDER}; "
            f"border-radius: 7px; padding: 7px 10px; color: {BRAND_YELLOW}; font-size: 12px;"
        )
        layout.addWidget(self.error_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.cancel_btn = QPushButton(cancel_label)
        self.cancel_btn.setProperty("secondary", "true")
        self.cancel_btn.clicked.connect(self.reject)
        self.unlock_btn = QPushButton(" Unlock")
        self.unlock_btn.setIcon(qta.icon("fa5s.lock-open", color="#090909"))
        self.unlock_btn.setDefault(True)
        self.unlock_btn.clicked.connect(self._attempt_unlock)
        btn_row.addWidget(self.cancel_btn)
        btn_row.addWidget(self.unlock_btn)
        layout.addLayout(btn_row)

        self.password_input.setFocus()

    def _set_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.setVisible(True)

    def _tick_cooldown(self) -> None:
        self._cooldown_remaining -= 1
        if self._cooldown_remaining <= 0:
            self._cooldown_timer.stop()
            self.unlock_btn.setEnabled(True)
            self.password_input.setEnabled(True)
            self.password_input.setFocus()
            self._set_error("You can try unlocking again.")
        else:
            self._set_error(
                f"Too many failed attempts. Wait {self._cooldown_remaining}s..."
            )

    def _attempt_unlock(self) -> None:
        if self._cooldown_remaining > 0:
            return
        password = self.password_input.text()
        if not password:
            self._set_error("Enter your password or PIN.")
            self.password_input.setFocus()
            return
        try:
            ok, key = self._verify_fn(password)
        except Exception as exc:  # noqa: BLE001
            self._set_error(str(exc))
            return

        if ok:
            self.cipher_key = key
            self.accept()
            return

        self._failed_attempts += 1
        self.password_input.clear()
        self.password_input.setFocus()
        if self._failed_attempts >= 5:
            self._cooldown_remaining = 5
            self.unlock_btn.setEnabled(False)
            self.password_input.setEnabled(False)
            self._set_error("Too many failed attempts. Wait 5s...")
            self._cooldown_timer.start()
        else:
            self._set_error("Incorrect password or PIN. Please try again.")


class SecurityDialog(QDialog):
    """Dialog to enable, update, or disable local app lock and encryption."""

    def __init__(
        self,
        parent: QWidget | None,
        lock_enabled: bool,
        encrypt_at_rest: bool = True,
        verify_fn: Callable[[str], tuple[bool, bytes | None]] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Security & App Lock")
        self.setMinimumWidth(460)
        self._lock_enabled = lock_enabled
        self._verify_fn = verify_fn or verify_password
        self._action = "enable"
        self._encryption_available = is_encryption_available()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(14)

        status_text = (
            "App Lock is currently enabled."
            if lock_enabled
            else "Protect your ledger with a local password or PIN at startup."
        )
        status_lbl = QLabel(status_text)
        status_lbl.setWordWrap(True)
        status_lbl.setStyleSheet(
            f"color: {BRAND_YELLOW if lock_enabled else TEXT_SECONDARY}; "
            f"font-size: 12.5px; font-weight: {'600' if lock_enabled else '400'};"
        )
        layout.addWidget(status_lbl)

        form = QFormLayout()
        form.setSpacing(11)

        self.current_input = QLineEdit()
        self.current_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.current_input.setPlaceholderText("Current password or PIN")
        if lock_enabled:
            form.addRow("Current Password:", self.current_input)

        self.new_input = QLineEdit()
        self.new_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.new_input.setPlaceholderText(f"At least {MIN_PASSWORD_LENGTH} characters")
        form.addRow(
            "New Password:" if lock_enabled else "Password / PIN:",
            self.new_input,
        )

        self.confirm_input = QLineEdit()
        self.confirm_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.confirm_input.setPlaceholderText("Re-enter password or PIN")
        form.addRow("Confirm Password:", self.confirm_input)

        layout.addLayout(form)

        self.encrypt_chk = QCheckBox(
            "Encrypt ledger, settings, backups, and AI key at rest"
        )
        if self._encryption_available:
            self.encrypt_chk.setChecked(encrypt_at_rest if lock_enabled else True)
            self.encrypt_chk.setToolTip(
                "Uses authenticated Fernet encryption with a scrypt-derived key."
            )
        else:
            self.encrypt_chk.setChecked(False)
            self.encrypt_chk.setEnabled(False)
            self.encrypt_chk.setToolTip(
                "Install the 'cryptography' package (pip install -r requirements.txt) to enable at-rest encryption."
            )
        layout.addWidget(self.encrypt_chk)

        if not self._encryption_available:
            crypto_note = QLabel(
                "At-rest encryption requires the 'cryptography' package. "
                "App Lock will still require your password at startup."
            )
            crypto_note.setWordWrap(True)
            crypto_note.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11.5px;")
            layout.addWidget(crypto_note)

        recovery_note = QLabel(
            "There is no password reset. Keep a backup of your data: if "
            "security.json is lost, encrypted files cannot be opened."
        )
        recovery_note.setWordWrap(True)
        recovery_note.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11.5px;")
        layout.addWidget(recovery_note)

        btn_row = QHBoxLayout()
        if lock_enabled:
            self.disable_btn = QPushButton("Disable App Lock")
            self.disable_btn.setProperty("danger", "true")
            self.disable_btn.clicked.connect(self._on_disable)
            btn_row.addWidget(self.disable_btn)
        btn_row.addStretch()

        cancel_btn = QPushButton("Cancel")
        cancel_btn.setProperty("secondary", "true")
        cancel_btn.clicked.connect(self.reject)
        save_label = "Update Password" if lock_enabled else "Enable App Lock"
        self.save_btn = QPushButton(save_label)
        self.save_btn.setDefault(True)
        self.save_btn.clicked.connect(self._on_save)
        btn_row.addWidget(cancel_btn)
        btn_row.addWidget(self.save_btn)
        layout.addLayout(btn_row)

    def _on_save(self) -> None:
        if self._lock_enabled:
            current = self.current_input.text()
            ok, _ = self._verify_fn(current)
            if not ok:
                QMessageBox.warning(
                    self, "Incorrect Password", "Current password or PIN is incorrect."
                )
                self.current_input.setFocus()
                self.current_input.selectAll()
                return

        new_pw = self.new_input.text()
        if len(new_pw) < MIN_PASSWORD_LENGTH:
            QMessageBox.warning(
                self,
                "Password Too Short",
                f"Password/PIN must be at least {MIN_PASSWORD_LENGTH} characters.",
            )
            self.new_input.setFocus()
            return
        if new_pw != self.confirm_input.text():
            QMessageBox.warning(
                self, "Mismatch", "New password and confirmation do not match."
            )
            self.confirm_input.setFocus()
            self.confirm_input.selectAll()
            return

        self._action = "change" if self._lock_enabled else "enable"
        self.accept()

    def _on_disable(self) -> None:
        current = self.current_input.text()
        ok, _ = self._verify_fn(current)
        if not ok:
            QMessageBox.warning(
                self, "Incorrect Password", "Enter your current password or PIN to disable App Lock."
            )
            self.current_input.setFocus()
            self.current_input.selectAll()
            return
        self._action = "disable"
        self.accept()

    def values(self) -> dict[str, Any]:
        """Return the requested security action and credentials."""
        return {
            "action": self._action,
            "current_password": self.current_input.text(),
            "new_password": self.new_input.text(),
            "encrypt_at_rest": self.encrypt_chk.isChecked(),
        }
