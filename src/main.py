"""
Finance Tracker Pro

A modern desktop application built with PyQt6, pandas, and matplotlib.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import urllib.request
from typing import Callable, Protocol

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import pandas as pd
import qtawesome as qta
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from PyQt6.QtCore import QDate, QThread, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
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
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

plt.style.use("dark_background")

try:
    import ai_features as _ai_features
except Exception as exc:  # pragma: no cover - depends on optional dependencies
    _ai_features = None
    AI_IMPORT_ERROR: str | None = str(exc)
else:
    AI_IMPORT_ERROR = None


class AiFeatures(Protocol):
    """Interface implemented by the optional AI feature module."""

    def analyze_spending(self, df: pd.DataFrame) -> str: ...

    def suggest_category(self, description: str, categories: list[str]) -> str | None: ...

    def budget_advice(self, df: pd.DataFrame, budgets: dict[str, float]) -> str: ...

    def chat_assistant(self, df: pd.DataFrame, question: str) -> str: ...

    def detect_unusual_spending(self, df: pd.DataFrame) -> str: ...


ai_features: AiFeatures | None = _ai_features

APP_VERSION = "1.0.0"
UPDATE_URL = "https://raw.githubusercontent.com/XcharizardY/FinanceTracker/main/data/version.json"
UPDATE_TIMEOUT_SEC = 5

AUTOSAVE_PATH = os.path.join(PROJECT_ROOT, "data", "autosave.csv")
LOGO_PATH = os.path.join(PROJECT_ROOT, "assets", "FinanceTracker.png")

COLUMNS = ["Date", "Type", "Category", "Account", "Amount", "Description"]
DEFAULT_CATEGORY = "Other"
TRANSACTION_TYPES = ("Income", "Expense")

BRAND_YELLOW = "#FFCC00"
BRAND_YELLOW_HOVER = "#E6B800"

LINE_COLORS = ["#00c8ff", "#ff4d6d", "#7cff6b"]
PIE_COLORS = ["#00c8ff", "#ff4d6d", "#ffd166", "#7cff6b", "#b388ff", "#ff8fab"]

UI_STYLE = f"""
QWidget {{
    background: #121212;
    color: #e0e0e0;
    font-family: 'Segoe UI', Arial, sans-serif;
    font-size: 13px;
}}

QPushButton {{
    background: {BRAND_YELLOW};
    color: #000000;
    font-weight: bold;
    padding: 8px 14px;
    border-radius: 6px;
    border: none;
}}
QPushButton:hover {{ background: {BRAND_YELLOW_HOVER}; }}
QPushButton:disabled {{ background: #2a2a2a; color: #666666; }}

QLineEdit, QComboBox, QDateEdit {{
    background: #1a1a1a;
    padding: 7px 10px;
    border-radius: 5px;
    border: 1px solid #2a2a2a;
    color: white;
}}
QLineEdit:focus, QComboBox:focus, QDateEdit:focus {{
    border: 1px solid {BRAND_YELLOW};
}}

QTableWidget {{
    background: #161616;
    border: 1px solid #222;
    border-radius: 6px;
    gridline-color: transparent;
    selection-background-color: #252525;
}}
QTableWidget::item {{
    padding: 6px;
    border-bottom: 1px solid #1f1f1f;
}}
QHeaderView::section {{
    background-color: #1e1e1e;
    padding: 6px;
    border: none;
    border-bottom: 2px solid #333;
    font-weight: bold;
    color: #aaa;
}}

QProgressBar {{
    background-color: #1a1a1a;
    border: none;
    border-radius: 5px;
    max-height: 10px;
    text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{
    background-color: {BRAND_YELLOW};
    border-radius: 5px;
}}
"""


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
    """Main application window and transaction workspace."""

    update_available = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Finance Tracker Pro")
        self.resize(1280, 800)

        if os.path.exists(LOGO_PATH):
            self.setWindowIcon(QIcon(LOGO_PATH))

        self.df = pd.DataFrame(columns=COLUMNS)
        self._dirty = False
        self.ai_thread: AIWorker | None = None

        self.categories = ["Salary", "Food", "Transport", "Entertainment", "Bills", "Other"]
        self.accounts = ["Cash", "Bank", "Credit Card"]
        self.budgets = {
            "Food": 500.0,
            "Transport": 300.0,
            "Entertainment": 300.0,
            "Bills": 1000.0,
            "Other": 400.0,
        }
        self.savings_goal = 5000.0

        self.update_available.connect(self._show_update_available)
        self.init_ui()
        self.apply_style()
        self.load_autosave_if_present()
        self.refresh_all()
        QTimer.singleShot(0, self.check_for_updates_async)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def load_autosave_if_present(self) -> None:
        """Restore the previous session if an autosave file exists."""
        if not os.path.exists(AUTOSAVE_PATH):
            return
        try:
            df = pd.read_csv(AUTOSAVE_PATH)
            if df.empty:
                return
            self.df = self._normalize_dataframe(df)
            self._dirty = False
            self.sync_categories_accounts_from_data()
        except Exception:  # noqa: BLE001 - a bad autosave must not block startup
            return

    def autosave(self) -> None:
        """Persist pending changes without interrupting the user."""
        if not self._dirty:
            return
        try:
            os.makedirs(os.path.dirname(AUTOSAVE_PATH), exist_ok=True)
            self.df.to_csv(AUTOSAVE_PATH, index=False)
            self._dirty = False
        except Exception:  # noqa: BLE001 - autosave is best-effort
            pass

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def init_ui(self) -> None:
        """Build the main window layout."""
        main_layout = QHBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        main_layout.addWidget(self.create_sidebar())

        content_widget = QWidget()
        content_layout = QVBoxLayout(content_widget)
        content_layout.setContentsMargins(25, 25, 25, 25)
        content_layout.setSpacing(18)

        content_layout.addLayout(self.create_dashboard())

        goal_container = QVBoxLayout()
        goal_container.setSpacing(6)

        goal_header_layout = QHBoxLayout()
        self.goal_label = QLabel(f"Savings Goal Progress (Goal: ${self.savings_goal:,.2f})")
        self.goal_label.setStyleSheet("font-weight: bold; color: #bbb; font-size: 12px;")

        set_goal_btn = QPushButton("Set Goal")
        set_goal_btn.setFixedWidth(90)
        set_goal_btn.setStyleSheet(
            f"background: #222; color: {BRAND_YELLOW}; border: 1px solid {BRAND_YELLOW}; "
            "font-weight: normal; padding: 4px;"
        )
        set_goal_btn.clicked.connect(self.set_savings_goal)

        goal_header_layout.addWidget(self.goal_label)
        goal_header_layout.addStretch()
        goal_header_layout.addWidget(set_goal_btn)

        goal_container.addLayout(goal_header_layout)

        self.goal_bar = QProgressBar()
        goal_container.addWidget(self.goal_bar)
        content_layout.addLayout(goal_container)

        content_layout.addWidget(self.create_entry_form())

        data_layout = QHBoxLayout()
        data_layout.setSpacing(20)

        self.table = QTableWidget()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        data_layout.addWidget(self.table, stretch=12)

        self.canvas = FigureCanvas(Figure(figsize=(6, 5.5)))
        data_layout.addWidget(self.canvas, stretch=10)

        content_layout.addLayout(data_layout)
        main_layout.addWidget(content_widget, stretch=1)

    def create_sidebar(self) -> QFrame:
        """Create the navigation and action sidebar."""
        sidebar = QFrame()
        sidebar.setFixedWidth(240)
        sidebar.setStyleSheet(
            """
            QFrame { background: #161616; border-right: 1px solid #222; }
            QPushButton { background: transparent; text-align: left; padding: 10px 12px; color: #bbb; font-weight: normal; border-radius: 4px; }
            QPushButton:hover { background: #202020; color: white; }
            QLabel { color: #666; font-size: 10px; font-weight: bold; letter-spacing: 1.2px; padding-left: 5px; margin-top: 15px; }
            """
        )
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(15, 20, 15, 20)
        layout.setSpacing(4)

        header_layout = QHBoxLayout()
        logo = QLabel()
        if os.path.exists(LOGO_PATH):
            logo.setPixmap(
                QPixmap(LOGO_PATH).scaled(
                    30,
                    30,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )

        title = QLabel(f"Finance <span style='color:{BRAND_YELLOW}'>Pro</span>")
        title.setTextFormat(Qt.TextFormat.RichText)
        title.setStyleSheet("font-size: 16px; font-weight: bold; border: none; margin-top: 0px;")

        header_layout.addWidget(logo)
        header_layout.addWidget(title)
        header_layout.addStretch()
        layout.addLayout(header_layout)
        layout.addSpacing(15)

        layout.addWidget(QLabel("DATA MANAGEMENT"))

        load_btn = QPushButton(" Load CSV")
        load_btn.setIcon(qta.icon("fa5s.folder-open", color="#aaa"))
        load_btn.clicked.connect(self.load_csv)
        layout.addWidget(load_btn)

        save_btn = QPushButton(" Save CSV")
        save_btn.setIcon(qta.icon("fa5s.save", color="#aaa"))
        save_btn.clicked.connect(self.save_csv)
        layout.addWidget(save_btn)

        export_btn = QPushButton(" Export Chart")
        export_btn.setIcon(qta.icon("fa5s.chart-pie", color="#aaa"))
        export_btn.clicked.connect(self.export_chart)
        layout.addWidget(export_btn)

        layout.addWidget(QLabel("CONFIGURATION"))

        manage_cat_btn = QPushButton(" Manage Categories")
        manage_cat_btn.setIcon(qta.icon("fa5s.tags", color="#aaa"))
        manage_cat_btn.clicked.connect(self.manage_categories)
        layout.addWidget(manage_cat_btn)

        manage_acc_btn = QPushButton(" Manage Accounts")
        manage_acc_btn.setIcon(qta.icon("fa5s.wallet", color="#aaa"))
        manage_acc_btn.clicked.connect(self.manage_accounts)
        layout.addWidget(manage_acc_btn)

        layout.addWidget(QLabel("AI ASSISTANT HUB"))

        self.ai_insights_btn = QPushButton(" Financial Insights")
        self.ai_insights_btn.setIcon(qta.icon("fa5s.lightbulb", color="#aaa"))
        self.ai_insights_btn.clicked.connect(self.run_ai_insights)
        layout.addWidget(self.ai_insights_btn)

        self.ai_budget_btn = QPushButton(" Budget Advisor")
        self.ai_budget_btn.setIcon(qta.icon("fa5s.chart-line", color="#aaa"))
        self.ai_budget_btn.clicked.connect(self.run_ai_budget_advisor)
        layout.addWidget(self.ai_budget_btn)

        self.ai_fraud_btn = QPushButton(" Fraud Check")
        self.ai_fraud_btn.setIcon(qta.icon("fa5s.shield-alt", color="#aaa"))
        self.ai_fraud_btn.clicked.connect(self.run_ai_fraud_check)
        layout.addWidget(self.ai_fraud_btn)

        self.ai_chat_btn = QPushButton(" AI Chat")
        self.ai_chat_btn.setIcon(qta.icon("fa5s.robot", color="#aaa"))
        self.ai_chat_btn.clicked.connect(self.run_ai_chat)
        layout.addWidget(self.ai_chat_btn)

        layout.addStretch()
        return sidebar

    def create_dashboard(self) -> QHBoxLayout:
        """Create the summary cards shown above the transaction table."""
        layout = QHBoxLayout()
        layout.setSpacing(15)

        self.income_card, self.income_value = self.create_card("Total Income", "#00c8ff")
        self.expense_card, self.expense_value = self.create_card("Total Expenses", "#ff4d6d")
        self.savings_card, self.savings_value = self.create_card("Net Savings", "#7cff6b")
        self.rate_card, self.rate_value = self.create_card(
            "Savings Rate", BRAND_YELLOW, text_color=BRAND_YELLOW
        )

        layout.addWidget(self.income_card)
        layout.addWidget(self.expense_card)
        layout.addWidget(self.savings_card)
        layout.addWidget(self.rate_card)
        return layout

    def create_card(
        self, title: str, accent_color: str, text_color: str = "white"
    ) -> tuple[QFrame, QLabel]:
        """Create a single dashboard summary card."""
        frame = QFrame()
        frame.setStyleSheet(
            f"""
            QFrame {{
                background: #181818;
                padding: 14px;
                border-radius: 8px;
                border: 1px solid #222;
                border-left: 4px solid {accent_color};
            }}
            QFrame:hover {{ background: #1d1d1d; }}
            """
        )
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(6, 4, 6, 4)

        label_title = QLabel(title)
        label_title.setStyleSheet(
            "font-size: 11px; color: #888; font-weight: bold; "
            "text-transform: uppercase; border: none;"
        )

        label_value = QLabel("$0.00")
        label_value.setStyleSheet(
            f"font-size: 22px; font-weight: bold; color: {text_color}; border: none;"
        )

        layout.addWidget(label_title)
        layout.addWidget(label_value)
        return frame, label_value

    def create_entry_form(self) -> QFrame:
        """Create the manual transaction entry form."""
        frame = QFrame()
        frame.setStyleSheet(
            "QFrame { background: #161616; border: 1px solid #222; border-radius: 8px; } "
            "QLabel { color: #aaa; border: none; }"
        )
        layout = QGridLayout(frame)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(10)

        self.date_input = QDateEdit()
        self.date_input.setDate(QDate.currentDate())
        self.type_input = QComboBox()
        self.type_input.addItems(list(TRANSACTION_TYPES))
        self.category_input = QComboBox()
        self.category_input.addItems(self.categories)
        self.account_input = QComboBox()
        self.account_input.addItems(self.accounts)
        self.amount_input = QLineEdit()
        self.amount_input.setPlaceholderText("0.00")
        self.desc_input = QLineEdit()
        self.desc_input.setPlaceholderText("What was this for?")

        layout.addWidget(QLabel("Date:"), 0, 0)
        layout.addWidget(self.date_input, 0, 1)
        layout.addWidget(QLabel("Type:"), 0, 2)
        layout.addWidget(self.type_input, 0, 3)
        layout.addWidget(QLabel("Category:"), 0, 4)
        layout.addWidget(self.category_input, 0, 5)

        layout.addWidget(QLabel("Account:"), 1, 0)
        layout.addWidget(self.account_input, 1, 1)
        layout.addWidget(QLabel("Amount:"), 1, 2)
        layout.addWidget(self.amount_input, 1, 3)
        layout.addWidget(QLabel("Description:"), 1, 4)
        layout.addWidget(self.desc_input, 1, 5)

        btn_layout = QHBoxLayout()
        self.ai_category_btn = QPushButton(" Auto-Categorize")
        self.ai_category_btn.setIcon(qta.icon("fa5s.magic", color="#000"))
        self.ai_category_btn.setStyleSheet(
            "background: #b388ff; color: black; font-weight: bold;"
        )
        self.ai_category_btn.clicked.connect(self.run_ai_category)

        add_btn = QPushButton(" Add Transaction")
        add_btn.setIcon(qta.icon("fa5s.plus-circle", color="#000"))
        add_btn.clicked.connect(self.add_transaction)

        btn_layout.addStretch()
        btn_layout.addWidget(self.ai_category_btn)
        btn_layout.addWidget(add_btn)

        layout.addLayout(btn_layout, 2, 0, 1, 6)
        return frame

    # ------------------------------------------------------------------
    # Data handling
    # ------------------------------------------------------------------

    def _normalize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and normalize imported transaction data."""
        required = {"Date", "Type", "Amount"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(
                f"CSV must include: {', '.join(sorted(missing))}."
            )

        data = df.copy()
        data["Amount"] = pd.to_numeric(data["Amount"], errors="coerce")
        data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
        data["Type"] = data["Type"].astype(str).str.strip().str.title()
        data = data[data["Type"].isin(TRANSACTION_TYPES)]
        data = data.dropna(subset=["Date", "Amount"])
        data["Amount"] = data["Amount"].astype(float)

        if "Category" not in data.columns:
            data["Category"] = DEFAULT_CATEGORY
        else:
            data["Category"] = (
                data["Category"].fillna(DEFAULT_CATEGORY).astype(str).str.strip()
            )
        data.loc[data["Category"] == "", "Category"] = DEFAULT_CATEGORY

        default_account = self.accounts[0] if self.accounts else "Default"
        if "Account" not in data.columns:
            data["Account"] = default_account
        else:
            data["Account"] = data["Account"].fillna(default_account).astype(str).str.strip()
        data.loc[data["Account"] == "", "Account"] = default_account

        if "Description" not in data.columns:
            data["Description"] = ""
        else:
            data["Description"] = data["Description"].fillna("").astype(str).str.strip()

        return data.loc[:, COLUMNS].reset_index(drop=True)

    def _ensure_dtypes(self) -> None:
        """Ensure Date and Amount columns use numeric/date dtypes."""
        if self.df.empty:
            return
        if "Date" in self.df.columns and not pd.api.types.is_datetime64_any_dtype(
            self.df["Date"]
        ):
            self.df["Date"] = pd.to_datetime(self.df["Date"], errors="coerce")
        if "Amount" in self.df.columns and not pd.api.types.is_numeric_dtype(
            self.df["Amount"]
        ):
            self.df["Amount"] = pd.to_numeric(self.df["Amount"], errors="coerce")

    def _compute_totals(self) -> tuple[float, float, float, float]:
        """Return income, expenses, savings, and savings rate."""
        income = float(self.df.loc[self.df["Type"] == "Income", "Amount"].sum())
        expense = float(self.df.loc[self.df["Type"] == "Expense", "Amount"].sum())
        savings = income - expense
        rate = (savings / income * 100) if income else 0.0
        return income, expense, savings, rate

    def _mark_dirty(self) -> None:
        """Flag the current session as needing an autosave."""
        self._dirty = True

    def load_csv(self) -> None:
        """Import one or more CSV files into the current session."""
        file_paths, _ = QFileDialog.getOpenFileNames(
            self, "Open CSV", "", "CSV Files (*.csv)"
        )
        if not file_paths:
            return
        try:
            frames = [self._normalize_dataframe(pd.read_csv(path)) for path in file_paths]
        except Exception as exc:  # noqa: BLE001 - report import errors to the user
            QMessageBox.critical(self, "Error", str(exc))
            return

        merged = pd.concat(frames, ignore_index=True) if frames else self.df.iloc[0:0]
        self.df = (
            pd.concat([self.df, merged], ignore_index=True)
            if not self.df.empty
            else merged
        )
        self._mark_dirty()
        self.sync_categories_accounts_from_data()
        self.refresh_all()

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
            self.df.to_csv(file_path, index=False)
        except Exception as exc:  # noqa: BLE001 - report export errors to the user
            QMessageBox.critical(self, "Error", str(exc))

    def add_transaction(self) -> None:
        """Validate the entry form and append a transaction."""
        amount_text = self.amount_input.text().strip()
        try:
            amount = float(amount_text)
            if not math.isfinite(amount) or amount <= 0:
                raise ValueError
        except ValueError:
            QMessageBox.warning(self, "Error", "Amount must be a positive number.")
            return

        new_row = {
            "Date": pd.Timestamp(self.date_input.date().toPyDate()),
            "Type": self.type_input.currentText(),
            "Category": self.category_input.currentText(),
            "Account": self.account_input.currentText(),
            "Amount": amount,
            "Description": self.desc_input.text().strip(),
        }
        self.df = pd.concat([self.df, pd.DataFrame([new_row])], ignore_index=True)
        self._mark_dirty()
        self.sync_categories_accounts_from_data()
        self.refresh_all()
        self.amount_input.clear()
        self.desc_input.clear()

    def refresh_all(self) -> None:
        """Refresh every dashboard component from the current data."""
        self._ensure_dtypes()
        income, expense, savings, rate = self._compute_totals()
        self.update_dashboard(income, expense, savings, rate)
        self.update_table()
        self.update_chart()
        self.update_goal(savings)
        self.autosave()

    # ------------------------------------------------------------------
    # Dashboard rendering
    # ------------------------------------------------------------------

    def update_dashboard(
        self, income: float, expense: float, savings: float, rate: float
    ) -> None:
        """Update the summary card values."""
        self.income_value.setText(self._format_currency(income))
        self.expense_value.setText(self._format_currency(expense))
        self.savings_value.setText(self._format_currency(savings))
        self.rate_value.setText(f"{rate:.1f}%")

    @staticmethod
    def _format_currency(value: float) -> str:
        """Format a value as currency with the sign before the dollar symbol."""
        sign = "-" if value < 0 else ""
        return f"{sign}${abs(value):,.2f}"

    def set_savings_goal(self) -> None:
        """Prompt the user for a new savings target."""
        value, ok = QInputDialog.getDouble(
            self, "Set Goal", "Target amount ($):", self.savings_goal, 1, 1e9, 2
        )
        if ok:
            self.savings_goal = value
            self.goal_label.setText(
                f"Savings Goal Progress (Goal: ${self.savings_goal:,.2f})"
            )
            self.update_goal(self._compute_totals()[2])

    def update_goal(self, savings: float) -> None:
        """Update the savings-goal progress bar."""
        if self.savings_goal <= 0:
            self.goal_bar.setValue(0)
            return
        percent = max(0, min(int((savings / self.savings_goal) * 100), 100))
        self.goal_bar.setValue(percent)

    def update_table(self) -> None:
        """Render the transaction table."""
        self.table.setUpdatesEnabled(False)
        try:
            self.table.setRowCount(len(self.df))
            self.table.setColumnCount(len(COLUMNS))
            self.table.setHorizontalHeaderLabels(COLUMNS)

            display_df = self.df.copy()
            if "Date" in display_df.columns:
                display_df["Date"] = (
                    pd.to_datetime(display_df["Date"], errors="coerce")
                    .dt.strftime("%Y-%m-%d")
                    .fillna("")
                )

            for row_index, row in enumerate(display_df.to_numpy()):
                for column_index, value in enumerate(row):
                    text = "" if pd.isna(value) else str(value)
                    self.table.setItem(row_index, column_index, QTableWidgetItem(text))
        finally:
            self.table.setUpdatesEnabled(True)

    def update_chart(self) -> None:
        """Render the cash-flow line chart and expense donut chart."""
        fig = self.canvas.figure
        fig.clear()
        fig.patch.set_facecolor("#121212")

        grid = fig.add_gridspec(2, 1, height_ratios=(1.2, 1.0))
        ax1 = fig.add_subplot(grid[0])
        ax2 = fig.add_subplot(grid[1])
        ax1.set_facecolor("#161616")
        ax2.set_facecolor("#161616")
        ax1.set_title("Cash Flow", color="white", fontsize=11, pad=10)
        ax2.set_title("Expenses by Category", color="white", fontsize=11, pad=10)

        if self.df.empty:
            ax1.text(
                0.5,
                0.5,
                "No transaction data yet",
                ha="center",
                va="center",
                color="#888",
                transform=ax1.transAxes,
            )
            ax1.set_xticks([])
            ax1.set_yticks([])
            ax2.axis("off")
            fig.tight_layout(pad=1.5)
            self.canvas.draw()
            return

        plot_df = self.df.copy()
        plot_df["Date"] = pd.to_datetime(plot_df["Date"], errors="coerce")
        plot_df["Amount"] = pd.to_numeric(plot_df["Amount"], errors="coerce")
        plot_df = plot_df.dropna(subset=["Date", "Amount"])
        if plot_df.empty:
            ax1.text(
                0.5,
                0.5,
                "No valid transaction dates",
                ha="center",
                va="center",
                color="#888",
                transform=ax1.transAxes,
            )
            ax1.set_xticks([])
            ax1.set_yticks([])
            ax2.axis("off")
            fig.tight_layout(pad=1.5)
            self.canvas.draw()
            return

        month_index = plot_df["Date"].dt.to_period("M")
        monthly = (
            plot_df.groupby([month_index, "Type"])["Amount"]
            .sum()
            .unstack(fill_value=0)
        )
        monthly["Savings"] = monthly.get("Income", 0) - monthly.get("Expense", 0)
        monthly = monthly.reindex(columns=["Income", "Expense", "Savings"], fill_value=0)
        monthly.index = monthly.index.astype(str)

        if not monthly.empty:
            monthly.plot(
                ax=ax1,
                color=LINE_COLORS,
                linewidth=2.0,
                marker="o",
                markersize=3,
            )

        ax1.set_xlabel("")
        ax1.tick_params(colors="gray", labelsize=8)
        ax1.grid(color="#222", alpha=0.8)

        legend = ax1.legend(fontsize=8, loc="upper left")
        if legend:
            legend.get_frame().set_facecolor("#161616")
            legend.get_frame().set_edgecolor("#333")
            for text in legend.get_texts():
                text.set_color("white")

        category = (
            plot_df.loc[plot_df["Type"] == "Expense"]
            .groupby("Category")["Amount"]
            .sum()
            .astype(float)
        )
        category = category[category > 0]
        if not category.empty:
            total_value = float(category.sum())
            wedges, _ = ax2.pie(
                category.values,
                colors=PIE_COLORS,
                wedgeprops={"edgecolor": "#161616", "linewidth": 2.0, "width": 0.45},
                startangle=90,
            )
            legend_labels = [
                f"{cat} ({value / total_value * 100:.0f}%)"
                for cat, value in zip(category.index, category.values)
            ]
            ax2.legend(
                wedges,
                legend_labels,
                loc="center left",
                bbox_to_anchor=(0.85, 0.5),
                fontsize=8,
                frameon=False,
                labelcolor="white",
            )
        else:
            ax2.axis("off")

        fig.tight_layout(pad=1.5, h_pad=3.0)
        self.canvas.draw()

    def export_chart(self) -> None:
        """Save the current chart as a PNG image."""
        path, _ = QFileDialog.getSaveFileName(self, "Save Chart", "", "PNG Files (*.png)")
        if not path:
            return
        if not path.lower().endswith(".png"):
            path += ".png"
        try:
            self.canvas.figure.savefig(path)
        except Exception as exc:  # noqa: BLE001 - report export errors to the user
            QMessageBox.critical(self, "Error", str(exc))

    def apply_style(self) -> None:
        """Apply the application-wide stylesheet."""
        self.setStyleSheet(UI_STYLE)

    # ------------------------------------------------------------------
    # AI actions
    # ------------------------------------------------------------------

    def _check_ai_ready(self) -> bool:
        """Return whether the optional AI module imported successfully."""
        if ai_features is None:
            QMessageBox.warning(
                self,
                "AI Error",
                f"ai_features.py import failed.\nDetails: {AI_IMPORT_ERROR}",
            )
            return False
        return True

    def _set_ai_buttons_enabled(self, enabled: bool) -> None:
        """Enable or disable every AI action button."""
        for button in (
            self.ai_insights_btn,
            self.ai_category_btn,
            self.ai_budget_btn,
            self.ai_fraud_btn,
            self.ai_chat_btn,
        ):
            button.setEnabled(enabled)

    def _run_ai_task(
        self,
        worker: Callable[[], str | None],
        on_success: Callable[[str], None],
    ) -> None:
        """Run an AI task on a worker thread and restore the UI afterwards."""
        if self.ai_thread is not None and self.ai_thread.isRunning():
            return

        self._set_ai_buttons_enabled(False)
        thread = AIWorker(worker)
        self.ai_thread = thread
        thread.finished_signal.connect(on_success)
        thread.error_signal.connect(self._show_ai_error)
        thread.finished.connect(self._on_ai_finished)
        thread.start()

    def _on_ai_finished(self) -> None:
        """Restore AI controls after a worker completes."""
        self._set_ai_buttons_enabled(True)
        thread = self.ai_thread
        self.ai_thread = None
        if thread is not None:
            thread.deleteLater()

    def run_ai_insights(self) -> None:
        """Request AI spending insights."""
        if not self._check_ai_ready() or ai_features is None:
            return
        df = self.df.copy()
        self._run_ai_task(
            lambda: ai_features.analyze_spending(df),
            self._show_ai_insights,
        )

    def _show_ai_insights(self, result: str) -> None:
        """Display AI spending insights."""
        QMessageBox.information(self, "AI Financial Insights", result)

    def run_ai_budget_advisor(self) -> None:
        """Request AI budget advice."""
        if not self._check_ai_ready() or ai_features is None:
            return
        df = self.df.copy()
        budgets = dict(self.budgets)
        self._run_ai_task(
            lambda: ai_features.budget_advice(df, budgets),
            self._show_ai_budget,
        )

    def _show_ai_budget(self, result: str) -> None:
        """Display AI budget advice."""
        QMessageBox.information(self, "AI Budget Advisor", result)

    def run_ai_fraud_check(self) -> None:
        """Request an AI unusual-spending check."""
        if not self._check_ai_ready() or ai_features is None:
            return
        df = self.df.copy()
        self._run_ai_task(
            lambda: ai_features.detect_unusual_spending(df),
            self._show_ai_fraud,
        )

    def _show_ai_fraud(self, result: str) -> None:
        """Display AI fraud-check results."""
        QMessageBox.information(self, "AI Fraud Detection", result)

    def run_ai_chat(self) -> None:
        """Ask the AI assistant a question about the current data."""
        if not self._check_ai_ready() or ai_features is None:
            return
        question, ok = QInputDialog.getMultiLineText(
            self, "AI Assistant Chat", "Ask a question about your finances:"
        )
        if not ok or not question.strip():
            return
        df = self.df.copy()
        question = question.strip()
        self._run_ai_task(
            lambda: ai_features.chat_assistant(df, question),
            self._show_ai_chat,
        )

    def _show_ai_chat(self, result: str) -> None:
        """Display an AI chat response."""
        QMessageBox.information(self, "AI Assistant Chat", result)

    def run_ai_category(self) -> None:
        """Suggest a category for the current description."""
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
        )

    def _apply_ai_category(self, category: str) -> None:
        """Select the category suggested by the AI."""
        if category:
            index = self.category_input.findText(category)
            if index >= 0:
                self.category_input.setCurrentIndex(index)

    def _show_ai_error(self, message: str) -> None:
        """Display an AI execution error."""
        QMessageBox.warning(self, "AI Execution Note", message)

    # ------------------------------------------------------------------
    # Categories, accounts, and updates
    # ------------------------------------------------------------------

    def manage_categories(self) -> None:
        """Add or remove transaction categories."""
        action, ok = QInputDialog.getItem(
            self,
            "Manage Categories",
            "Action:",
            ["Add Category", "Remove Category"],
            0,
            False,
        )
        if not ok:
            return
        if action == "Add Category":
            name, ok = QInputDialog.getText(self, "Add", "Category name:")
            name = name.strip()
            if ok and name and name not in self.categories:
                self.categories.append(name)
                self.category_input.addItem(name)
        elif self.categories:
            name, ok = QInputDialog.getItem(
                self, "Remove", "Select:", self.categories, 0, False
            )
            if ok and name in self.categories:
                self.categories.remove(name)
                self.budgets.pop(name, None)
                index = self.category_input.findText(name)
                if index >= 0:
                    self.category_input.removeItem(index)

    def manage_accounts(self) -> None:
        """Add or remove accounts."""
        action, ok = QInputDialog.getItem(
            self,
            "Manage Accounts",
            "Action:",
            ["Add Account", "Remove Account"],
            0,
            False,
        )
        if not ok:
            return
        if action == "Add Account":
            name, ok = QInputDialog.getText(self, "Add", "Account name:")
            name = name.strip()
            if ok and name and name not in self.accounts:
                self.accounts.append(name)
                self.account_input.addItem(name)
        elif len(self.accounts) > 1:
            name, ok = QInputDialog.getItem(
                self, "Remove", "Select:", self.accounts, 0, False
            )
            if ok and name in self.accounts:
                self.accounts.remove(name)
                index = self.account_input.findText(name)
                if index >= 0:
                    self.account_input.removeItem(index)

    def sync_categories_accounts_from_data(self) -> None:
        """Add categories and accounts discovered in loaded data."""
        if self.df.empty:
            return
        if "Category" in self.df.columns:
            for name in sorted(set(self.df["Category"].dropna().astype(str))):
                if name and name not in self.categories:
                    self.categories.append(name)
                    self.category_input.addItem(name)
        if "Account" in self.df.columns:
            for name in sorted(set(self.df["Account"].dropna().astype(str))):
                if name and name not in self.accounts:
                    self.accounts.append(name)
                    self.account_input.addItem(name)

    def check_for_updates_async(self) -> None:
        """Check for a newer release in the background."""
        threading.Thread(
            target=self._check_for_updates_worker,
            name="update-check",
            daemon=True,
        ).start()

    def _check_for_updates_worker(self) -> None:
        """Fetch version metadata and notify the UI when an update exists."""
        try:
            request = urllib.request.Request(
                UPDATE_URL,
                headers={"User-Agent": f"FinanceTrackerPro/{APP_VERSION}"},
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
        """Show the update notification on the GUI thread."""
        QMessageBox.information(
            self, "Update Available", f"Version {latest} is available."
        )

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

    def closeEvent(self, event: QCloseEvent) -> None:
        """Flush pending changes when the window closes."""
        self.autosave()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = FinanceApp()
    window.show()
    sys.exit(app.exec())
