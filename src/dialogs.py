"""Modal dialogs for transaction editing, list management, and app settings."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pandas as pd
import qtawesome as qta
from PyQt6.QtCore import QDate, Qt
from PyQt6.QtWidgets import (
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

from models import (
    DEFAULT_CATEGORY,
    TRANSACTION_TYPES,
    TRANSFER_CATEGORY,
    format_currency,
)
from theme import BORDER_SUBTLE, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY


def _style_dialog_buttons(buttons: QDialogButtonBox) -> None:
    """Make dismissal visually secondary to the dialog's primary action."""
    cancel = buttons.button(QDialogButtonBox.StandardButton.Cancel)
    if cancel is not None:
        cancel.setProperty("secondary", "true")
        cancel.style().unpolish(cancel)
        cancel.style().polish(cancel)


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
            self.suggest_btn.setIcon(qta.icon("fa5s.magic", color="#DDD6FE"))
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
            dt = pd.to_datetime(initial.get("Date"), errors="coerce")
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
        desc = self.desc_input.text().strip()
        if not desc:
            QMessageBox.information(self, "Missing Description", "Enter a description first.")
            return
        cat = self._suggest_fn(desc, self._categories)
        if cat:
            self._select_combo(self.category_input, cat)

    def _on_accept(self) -> None:
        try:
            amt = float(self.amount_input.text().strip())
            if not math.isfinite(amt) or amt <= 0:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "Invalid Amount", "Amount must be a positive number.")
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
        return {
            "Date": pd.Timestamp(self.date_input.date().toPyDate()),
            "Type": self.type_input.currentText(),
            "Category": TRANSFER_CATEGORY if is_transfer else self.category_input.currentText(),
            "Account": self.account_input.currentText(),
            "Transfer To": self.to_account_input.currentText() if is_transfer else "",
            "Amount": float(self.amount_input.text().strip()),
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

        self.api_key_input = QLineEdit()
        self.api_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_input.setPlaceholderText("sk-... (optional)")
        self.api_key_input.setToolTip(
            "Leave empty to use the built-in offline analytics engine."
        )
        self.api_key_input.setText(ai_config.get("api_key", ""))

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.addItems(["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-3.5-turbo"])
        self.model_combo.setCurrentText(ai_config.get("model", "gpt-4o-mini") or "gpt-4o-mini")

        self.base_url_input = QLineEdit()
        self.base_url_input.setPlaceholderText("Optional API base URL")
        self.base_url_input.setToolTip(
            "Only needed for OpenAI-compatible endpoints other than api.openai.com."
        )
        self.base_url_input.setText(ai_config.get("base_url", ""))

        form.addRow("Savings Goal:", self.goal_spin)

        ai_section = QLabel("AI assistant (optional)")
        ai_section.setStyleSheet(section_style)
        form.addRow(ai_section)

        form.addRow("OpenAI API Key:", self.api_key_input)
        form.addRow("AI Model:", self.model_combo)
        form.addRow("Custom Base URL:", self.base_url_input)
        layout.addLayout(form)

        hint = QLabel("Leave the API key empty to use the offline analytics engine.")
        hint.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11.5px;")
        layout.addWidget(hint)

        note = QLabel("AI settings are saved to ai_config.json (ignored by git).")
        note.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11.5px;")
        layout.addWidget(note)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        _style_dialog_buttons(buttons)
        layout.addWidget(buttons)

    def values(self) -> dict[str, Any]:
        return {
            "savings_goal": float(self.goal_spin.value()),
            "api_key": self.api_key_input.text().strip(),
            "model": self.model_combo.currentText().strip() or "gpt-4o-mini",
            "base_url": self.base_url_input.text().strip(),
        }
