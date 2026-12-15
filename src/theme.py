"""Shared charcoal-and-yellow theme palette and reusable Qt style constants.

The interface is deliberately monochrome: the logo yellow is the only
chromatic color, while warm blacks, grays, and off-whites carry the rest of
the hierarchy. Meaning is never conveyed by color alone.
"""

from __future__ import annotations

import os

# Core surface hierarchy (warm obsidian)
BG_CANVAS = "#0A0A0B"
BG_SIDEBAR = "#0F0F10"
BG_CARD = "#141416"
BG_ELEVATED = "#1A1A1D"
BG_HOVER = "#212125"
BG_INPUT = "#0D0D0F"
BG_SELECTION = "#2E2814"

# Hairline borders
BORDER_SUBTLE = "#242428"
BORDER_DEFAULT = "#333338"
BORDER_STRONG = "#47474E"
BORDER_FOCUS = "#FFDE59"

# Text hierarchy
TEXT_PRIMARY = "#F4F1E8"
TEXT_SECONDARY = "#A8A59B"
TEXT_MUTED = "#858277"
TEXT_ON_YELLOW = "#090909"

# Brand yellow, sampled from the logo
BRAND_YELLOW = "#FFDE59"
BRAND_YELLOW_HOVER = "#F2CE3F"
BRAND_YELLOW_PRESSED = "#DDBB31"
BRAND_YELLOW_TINT = "#2A2410"
BRAND_YELLOW_TINT_STRONG = "#3A3215"
BRAND_YELLOW_BORDER = "#5A4C1D"
BRAND_YELLOW_PALE = "#FFE98A"
BRAND_YELLOW_DEEP = "#B89A2E"

# Sequential ramp used by categorical charts. Lightness, not hue, carries the
# distinction between slices.
YELLOW_RAMP = (
    BRAND_YELLOW,
    "#EACB4A",
    "#D5B63F",
    "#BC9F35",
    "#9F852C",
    "#806A24",
    "#62521C",
)

_ASSETS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets"
)
_CHECKMARK_PATH = os.path.join(_ASSETS_DIR, "checkmark.svg").replace("\\", "/")
_CHEVRON_UP_PATH = os.path.join(_ASSETS_DIR, "chevron-up.svg").replace("\\", "/")
_CHEVRON_DOWN_PATH = os.path.join(_ASSETS_DIR, "chevron-down.svg").replace("\\", "/")

# Monochrome semantic aliases. Income and alerts use the brand hue; expenses
# and transfers stay in the warm-neutral text scale.
COLOR_INCOME = BRAND_YELLOW
COLOR_INCOME_TINT = BRAND_YELLOW_TINT
COLOR_EXPENSE = TEXT_PRIMARY
COLOR_EXPENSE_TINT = BG_ELEVATED
COLOR_TRANSFER = TEXT_SECONDARY
COLOR_TRANSFER_TINT = BG_ELEVATED
COLOR_WARNING = BRAND_YELLOW
COLOR_AI = BRAND_YELLOW
COLOR_AI_TINT = BRAND_YELLOW_TINT
COLOR_AI_BORDER = BRAND_YELLOW_BORDER

# Icon defaults
ICON_ON_YELLOW = TEXT_ON_YELLOW
ICON_DEFAULT = TEXT_SECONDARY
ICON_ACTIVE = BRAND_YELLOW
ICON_MUTED = TEXT_MUTED

CARD_STYLE = (
    f"QFrame#cardPanel {{ background: {BG_CARD}; border: 1px solid {BORDER_SUBTLE}; "
    f"border-radius: 12px; }}"
)

CHAT_LOG_STYLE = (
    f"QTextEdit {{ background: {BG_CANVAS}; border: 1px solid {BORDER_SUBTLE}; "
    f"border-radius: 8px; padding: 10px; }}"
)


def build_app_stylesheet() -> str:
    """Return the global Qt stylesheet for Finance Tracker."""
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
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 12px;
}}

QPushButton {{
    background: {BRAND_YELLOW};
    color: {TEXT_ON_YELLOW};
    font-weight: 600;
    padding: 7px 14px;
    border-radius: 8px;
    border: 1px solid {BRAND_YELLOW};
    min-height: 18px;
}}
QPushButton:hover {{
    background: {BRAND_YELLOW_HOVER};
    border-color: {BRAND_YELLOW_HOVER};
}}
QPushButton:pressed {{
    background: {BRAND_YELLOW_PRESSED};
    border-color: {BRAND_YELLOW_PRESSED};
}}
QPushButton:focus {{
    border: 2px solid {TEXT_ON_YELLOW};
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
    border-color: {BORDER_STRONG};
    color: {TEXT_PRIMARY};
}}
QPushButton[secondary="true"]:pressed {{
    background: {BG_CARD};
    border-color: {BORDER_DEFAULT};
}}
QPushButton[secondary="true"]:checked {{
    background: {BRAND_YELLOW_TINT};
    color: {BRAND_YELLOW};
    border-color: {BRAND_YELLOW_BORDER};
}}
QPushButton[secondary="true"]:focus,
QPushButton[danger="true"]:focus {{
    border: 1px solid {BRAND_YELLOW};
}}

QPushButton[danger="true"] {{
    background: transparent;
    color: {TEXT_SECONDARY};
    border: 1px solid {BORDER_DEFAULT};
    font-weight: 600;
}}
QPushButton[danger="true"]:hover {{
    background: {BG_HOVER};
    color: {TEXT_PRIMARY};
    border-color: {BRAND_YELLOW_BORDER};
}}
QPushButton[danger="true"]:pressed {{
    background: {BG_CARD};
    border-color: {BORDER_DEFAULT};
}}

QPushButton[aiAccent="true"] {{
    background: {BRAND_YELLOW_TINT};
    color: {BRAND_YELLOW};
    border: 1px solid {BRAND_YELLOW_BORDER};
    font-weight: 600;
}}
QPushButton[aiAccent="true"]:hover {{
    background: {BRAND_YELLOW_TINT_STRONG};
    border-color: {BRAND_YELLOW};
    color: {BRAND_YELLOW_PALE};
}}
QPushButton[aiAccent="true"]:pressed {{
    background: {BRAND_YELLOW_TINT};
    border-color: {BRAND_YELLOW_DEEP};
}}
QPushButton[aiAccent="true"]:focus {{
    border: 2px solid {BRAND_YELLOW};
}}

QPushButton[report="true"] {{
    background: {BG_CARD};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_SUBTLE};
    border-left: 3px solid {BRAND_YELLOW};
    border-radius: 9px;
    font-weight: 600;
    text-align: left;
    padding: 11px 14px;
}}
QPushButton[report="true"]:hover {{
    background: {BG_ELEVATED};
    border-color: {BORDER_DEFAULT};
    border-left: 3px solid {BRAND_YELLOW};
}}
QPushButton[report="true"]:pressed {{
    background: {BG_CARD};
}}
QPushButton[report="true"]:focus {{
    border: 1px solid {BRAND_YELLOW};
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
QPushButton[chip="true"]:pressed {{
    background: {BRAND_YELLOW_TINT};
    color: {BRAND_YELLOW};
}}

QPushButton[secondary="true"]:disabled,
QPushButton[danger="true"]:disabled,
QPushButton[aiAccent="true"]:disabled,
QPushButton[report="true"]:disabled {{
    background: {BG_CARD};
    color: {TEXT_MUTED};
    border: 1px solid {BORDER_SUBTLE};
}}

QMessageBox QPushButton,
QInputDialog QPushButton {{
    background: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_DEFAULT};
    font-weight: 500;
    min-width: 78px;
}}
QMessageBox QPushButton:hover,
QInputDialog QPushButton:hover {{
    background: {BG_HOVER};
    border-color: {BORDER_STRONG};
}}
QMessageBox QPushButton:default,
QInputDialog QPushButton:default {{
    background: {BRAND_YELLOW};
    color: {TEXT_ON_YELLOW};
    border-color: {BRAND_YELLOW};
    font-weight: 600;
}}
QMessageBox QPushButton:default:hover,
QInputDialog QPushButton:default:hover {{
    background: {BRAND_YELLOW_HOVER};
    border-color: {BRAND_YELLOW_HOVER};
}}
QMessageBox QPushButton:focus,
QInputDialog QPushButton:focus {{
    border: 2px solid {BRAND_YELLOW};
}}
QMessageBox QPushButton:default:focus,
QInputDialog QPushButton:default:focus {{
    border: 2px solid {TEXT_ON_YELLOW};
}}

QCheckBox {{
    spacing: 8px;
    color: {TEXT_SECONDARY};
    background: transparent;
}}
QCheckBox:hover {{
    color: {TEXT_PRIMARY};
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
    image: url("{_CHECKMARK_PATH}");
    background: {BRAND_YELLOW};
    border-color: {BRAND_YELLOW};
}}
QCheckBox::indicator:checked:hover {{
    background: {BRAND_YELLOW_HOVER};
    border-color: {BRAND_YELLOW_HOVER};
}}

QLineEdit, QComboBox, QDateEdit, QDoubleSpinBox, QTextEdit {{
    background: {BG_INPUT};
    padding: 6px 10px;
    border-radius: 8px;
    border: 1px solid {BORDER_SUBTLE};
    color: {TEXT_PRIMARY};
    selection-background-color: {BRAND_YELLOW_TINT_STRONG};
    selection-color: {BRAND_YELLOW_PALE};
}}
QLineEdit:hover, QComboBox:hover, QDateEdit:hover, QDoubleSpinBox:hover, QTextEdit:hover {{
    border-color: {BORDER_DEFAULT};
}}
QLineEdit:focus, QComboBox:focus, QDateEdit:focus, QDoubleSpinBox:focus, QTextEdit:focus {{
    border: 1px solid {BRAND_YELLOW};
    background: {BG_ELEVATED};
}}
QLineEdit:disabled, QComboBox:disabled, QDateEdit:disabled,
QDoubleSpinBox:disabled, QTextEdit:disabled {{
    color: {TEXT_MUTED};
    background: {BG_CARD};
    border-color: {BORDER_SUBTLE};
}}

QComboBox::drop-down, QDateEdit::drop-down {{
    border: none;
    width: 24px;
    background: transparent;
}}

QDoubleSpinBox {{
    padding-right: 26px;
}}
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    width: 20px;
    background: transparent;
    border: none;
}}
QDoubleSpinBox::up-button {{
    subcontrol-position: top right;
}}
QDoubleSpinBox::down-button {{
    subcontrol-position: bottom right;
}}
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {{
    background: {BG_HOVER};
    border-radius: 4px;
}}
QDoubleSpinBox::up-arrow {{
    image: url("{_CHEVRON_UP_PATH}");
    width: 8px;
    height: 8px;
}}
QDoubleSpinBox::down-arrow {{
    image: url("{_CHEVRON_DOWN_PATH}");
    width: 8px;
    height: 8px;
}}

QComboBox QAbstractItemView {{
    background: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_DEFAULT};
    border-radius: 7px;
    padding: 4px;
    outline: none;
    selection-background-color: {BRAND_YELLOW_TINT_STRONG};
    selection-color: {BRAND_YELLOW};
}}

QMenu {{
    background: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
    border: 1px solid {BORDER_DEFAULT};
    border-radius: 8px;
    padding: 5px;
}}
QMenu::item {{
    padding: 7px 26px 7px 10px;
    border-radius: 5px;
}}
QMenu::item:selected {{
    background: {BRAND_YELLOW_TINT_STRONG};
    color: {BRAND_YELLOW};
}}
QMenu::item:disabled {{
    color: {TEXT_MUTED};
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER_SUBTLE};
    margin: 5px 8px;
}}

QTableWidget, QListWidget {{
    background: {BG_CARD};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 10px;
    gridline-color: transparent;
    selection-background-color: {BG_SELECTION};
    selection-color: {TEXT_PRIMARY};
    alternate-background-color: {BG_ELEVATED};
    outline: none;
}}
QTableWidget::item {{
    padding: 6px 8px;
    border-bottom: 1px solid {BORDER_SUBTLE};
}}
QTableWidget::item:hover {{
    background: {BG_HOVER};
}}
QTableWidget::item:selected {{
    background: {BG_SELECTION};
    color: {TEXT_PRIMARY};
}}
QListWidget::item {{
    padding: 8px 10px;
    border-radius: 6px;
    margin: 1px 4px;
}}
QListWidget::item:hover {{
    background: {BG_HOVER};
}}
QListWidget::item:selected {{
    background: {BG_SELECTION};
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
QTableCornerButton::section {{
    background: {BG_ELEVATED};
    border: none;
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
    background: {BRAND_YELLOW};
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
    background: {BORDER_STRONG};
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
    background: {BORDER_STRONG};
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
