"""Shared dark theme palette and reusable Qt style constants."""

from __future__ import annotations

# Core surface hierarchy (deep obsidian slate)
BG_CANVAS = "#0D1017"
BG_SIDEBAR = "#11151F"
BG_CARD = "#161B26"
BG_ELEVATED = "#1C2230"
BG_HOVER = "#212838"
BG_INPUT = "#121722"

# Hairline borders
BORDER_SUBTLE = "#232B3B"
BORDER_DEFAULT = "#2D374B"
BORDER_FOCUS = "#F5C542"

# Text hierarchy
TEXT_PRIMARY = "#F1F5F9"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"

# Brand & semantic colors
BRAND_YELLOW = "#F5C542"
BRAND_YELLOW_HOVER = "#E5B532"
BRAND_YELLOW_TINT = "#241F13"
BRAND_YELLOW_BORDER = "#4B3F1D"

COLOR_INCOME = "#34D399"
COLOR_INCOME_TINT = "#122B24"
COLOR_EXPENSE = "#FB7185"
COLOR_EXPENSE_TINT = "#2E1720"
COLOR_TRANSFER = "#60A5FA"
COLOR_TRANSFER_TINT = "#162438"
COLOR_WARNING = "#FBBF24"
COLOR_AI = "#A78BFA"
COLOR_AI_TINT = "#221D36"
COLOR_AI_BORDER = "#42366E"

CARD_STYLE = (
    f"QFrame#cardPanel {{ background: {BG_CARD}; border: 1px solid {BORDER_SUBTLE}; "
    "border-radius: 10px; }}"
)


def build_app_stylesheet() -> str:
    """Return the global Qt stylesheet for Finance Tracker Pro."""
    return f"""
QWidget {{
    background: {BG_CANVAS};
    color: {TEXT_PRIMARY};
    font-family: 'Segoe UI', 'Inter', Arial, sans-serif;
    font-size: 13px;
}}

QLabel {{
    background: transparent;
}}

QDialog {{
    background: {BG_CANVAS};
}}

QToolTip {{
    background: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_DEFAULT};
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
}}

QPushButton {{
    background: {BRAND_YELLOW};
    color: #0B0E14;
    font-weight: 600;
    padding: 7px 14px;
    border-radius: 7px;
    border: 1px solid {BRAND_YELLOW};
    min-height: 18px;
}}
QPushButton:hover {{
    background: {BRAND_YELLOW_HOVER};
    border-color: {BRAND_YELLOW_HOVER};
}}
QPushButton:focus {{
    border: 2px solid #FFFFFF;
}}
QPushButton:disabled {{
    background: {BG_ELEVATED};
    color: {TEXT_MUTED};
    border-color: {BORDER_SUBTLE};
}}

QPushButton[secondary="true"] {{
    background: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_DEFAULT};
    font-weight: 500;
}}
QPushButton[secondary="true"]:hover {{
    background: {BG_HOVER};
    border-color: #3E4C66;
    color: #FFFFFF;
}}
QPushButton[secondary="true"]:focus,
QPushButton[danger="true"]:focus {{
    border: 1px solid #CBD5E1;
}}

QPushButton[danger="true"] {{
    background: {COLOR_EXPENSE_TINT};
    color: #FDA4AF;
    border: 1px solid #5B2433;
    font-weight: 600;
}}
QPushButton[danger="true"]:hover {{
    background: #3B1C27;
    border-color: {COLOR_EXPENSE};
}}

QPushButton[aiAccent="true"] {{
    background: {COLOR_AI_TINT};
    color: #DDD6FE;
    border: 1px solid {COLOR_AI_BORDER};
    font-weight: 600;
}}
QPushButton[aiAccent="true"]:hover {{
    background: #2C2447;
    border-color: {COLOR_AI};
    color: #FFFFFF;
}}
QPushButton[aiAccent="true"]:focus {{
    border: 2px solid {COLOR_AI};
}}

QPushButton[report="true"] {{
    background: {BG_CARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-left: 3px solid {BRAND_YELLOW};
    border-radius: 8px;
    font-weight: 600;
    text-align: left;
    padding: 11px 14px;
}}
QPushButton[report="true"]:hover {{
    background: {BG_ELEVATED};
    border-color: {BORDER_DEFAULT};
    border-left: 3px solid {BRAND_YELLOW};
}}
QPushButton[report="true"]:focus {{
    border: 1px solid #FFFFFF;
    border-left: 3px solid {BRAND_YELLOW};
}}

QPushButton[chip="true"] {{
    background: {BG_ELEVATED};
    color: {TEXT_SECONDARY};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 13px;
    font-size: 11.5px;
    font-weight: 500;
    padding: 4px 11px;
    min-height: 16px;
}}
QPushButton[chip="true"]:hover {{
    background: {BG_HOVER};
    color: {TEXT_PRIMARY};
    border-color: {BRAND_YELLOW_BORDER};
}}

QPushButton[secondary="true"]:disabled,
QPushButton[danger="true"]:disabled,
QPushButton[aiAccent="true"]:disabled,
QPushButton[report="true"]:disabled {{
    background: {BG_CARD};
    color: {TEXT_MUTED};
    border: 1px solid {BORDER_SUBTLE};
}}

QCheckBox {{
    spacing: 8px;
    color: {TEXT_SECONDARY};
    background: transparent;
}}
QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border: 1px solid {BORDER_DEFAULT};
    border-radius: 4px;
    background: {BG_INPUT};
}}
QCheckBox::indicator:hover {{
    border-color: {BRAND_YELLOW};
}}
QCheckBox::indicator:checked {{
    background: {BRAND_YELLOW};
    border-color: {BRAND_YELLOW};
}}

QLineEdit, QComboBox, QDateEdit, QDoubleSpinBox, QTextEdit {{
    background: {BG_INPUT};
    padding: 6px 10px;
    border-radius: 7px;
    border: 1px solid {BORDER_SUBTLE};
    color: {TEXT_PRIMARY};
    selection-background-color: {BRAND_YELLOW_TINT};
    selection-color: {BRAND_YELLOW};
}}
QLineEdit:hover, QComboBox:hover, QDateEdit:hover, QDoubleSpinBox:hover {{
    border-color: {BORDER_DEFAULT};
}}
QLineEdit:focus, QComboBox:focus, QDateEdit:focus, QDoubleSpinBox:focus, QTextEdit:focus {{
    border: 1px solid {BORDER_FOCUS};
    background: #141A26;
}}

QComboBox::drop-down, QDateEdit::drop-down {{
    border: none;
    width: 24px;
    background: transparent;
}}

QDoubleSpinBox {{
    padding-right: 22px;
}}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    width: 18px;
    background: {BG_ELEVATED};
    border-left: 1px solid {BORDER_SUBTLE};
}}
QDoubleSpinBox::up-button {{
    subcontrol-position: top right;
    border-top-right-radius: 6px;
    border-bottom: 1px solid {BORDER_SUBTLE};
}}
QDoubleSpinBox::down-button {{
    subcontrol-position: bottom right;
    border-bottom-right-radius: 6px;
}}
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {{
    background: {BG_HOVER};
}}

QComboBox QAbstractItemView {{
    background: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_DEFAULT};
    border-radius: 6px;
    padding: 4px;
    outline: none;
    selection-background-color: {BRAND_YELLOW_TINT};
    selection-color: {BRAND_YELLOW};
}}

QTableWidget, QListWidget {{
    background: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 9px;
    gridline-color: transparent;
    selection-background-color: {BG_HOVER};
    alternate-background-color: #141923;
    outline: none;
}}
QTableWidget::item {{
    padding: 5px 7px;
    border-bottom: 1px solid #1E2534;
}}
QTableWidget::item:selected {{
    background: {BG_HOVER};
    color: #FFFFFF;
}}
QListWidget::item {{
    padding: 7px 10px;
    border-radius: 5px;
    margin: 1px 4px;
}}
QListWidget::item:selected {{
    background: {BG_HOVER};
    color: {BRAND_YELLOW};
    border-left: 3px solid {BRAND_YELLOW};
}}

QHeaderView::section {{
    background-color: {BG_ELEVATED};
    padding: 7px 6px;
    border: none;
    border-bottom: 1px solid {BORDER_DEFAULT};
    font-weight: 600;
    font-size: 11.5px;
    color: {TEXT_SECONDARY};
}}

QProgressBar {{
    background-color: {BG_INPUT};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 5px;
    max-height: 9px;
    text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{
    background: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0 {BRAND_YELLOW},
        stop: 1 {COLOR_INCOME}
    );
    border-radius: 4px;
}}

QSplitter::handle {{
    background: transparent;
    width: 10px;
    height: 10px;
}}
QSplitter::handle:hover {{
    background: {BORDER_SUBTLE};
    border-radius: 3px;
}}

QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px;
}}
QScrollBar::handle:vertical {{
    background: {BORDER_DEFAULT};
    border-radius: 4px;
    min-height: 28px;
}}
QScrollBar::handle:vertical:hover {{
    background: #3E4C66;
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    height: 0px;
    background: transparent;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 8px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: {BORDER_DEFAULT};
    border-radius: 4px;
    min-width: 28px;
}}
QScrollBar::handle:horizontal:hover {{
    background: #3E4C66;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    width: 0px;
    background: transparent;
}}

QStatusBar {{
    background: {BG_SIDEBAR};
    border-top: 1px solid {BORDER_SUBTLE};
    color: {TEXT_SECONDARY};
    font-size: 12px;
    padding: 2px 10px;
}}
"""
