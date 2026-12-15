"""Data normalization, filtering, analytics, and persistence helpers."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from urllib.parse import urlsplit

import pandas as pd

from security import read_protected_bytes, write_protected_bytes

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# Kept for existing installations: the folder name is part of the on-disk
# data location, so renaming it would strand users' saved ledgers.
APP_NAME = "FinanceTrackerPro"
BACKUP_KEEP = 12


def default_user_data_dir() -> str:
    """Return the per-user directory used for live application data.

    Set ``FINANCE_TRACKER_DATA_DIR`` to override it (useful for portable
    installs and for keeping test runs away from real user data).
    """
    override = os.environ.get("FINANCE_TRACKER_DATA_DIR", "").strip()
    if override:
        return os.path.abspath(os.path.expanduser(override))
    if os.name == "nt":
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
        return os.path.join(base, APP_NAME)
    if sys.platform == "darwin":
        return os.path.join(
            os.path.expanduser("~"), "Library", "Application Support", APP_NAME
        )
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share"
    )
    return os.path.join(base, APP_NAME)


USER_DATA_DIR = default_user_data_dir()
AUTOSAVE_PATH = os.path.join(USER_DATA_DIR, "autosave.csv")
SETTINGS_PATH = os.path.join(USER_DATA_DIR, "settings.json")
AI_CONFIG_PATH = os.path.join(USER_DATA_DIR, "ai_config.json")
BACKUP_DIR = os.path.join(USER_DATA_DIR, "backups")

SAMPLE_PATH = os.path.join(PROJECT_ROOT, "examples", "sample.csv")
LEGACY_AUTOSAVE_PATH = os.path.join(DATA_DIR, "autosave.csv")
LEGACY_SETTINGS_PATH = os.path.join(DATA_DIR, "settings.json")
LEGACY_AI_CONFIG_PATH = os.path.join(PROJECT_ROOT, "ai_config.json")
LOGO_PATH = os.path.join(PROJECT_ROOT, "assets", "FinanceTracker.png")
LOGO_MARK_PATH = os.path.join(PROJECT_ROOT, "assets", "FinanceTracker-mark.png")


def _files_identical(first: str, second: str) -> bool:
    """Return True when two files have byte-identical contents."""
    try:
        if os.path.getsize(first) != os.path.getsize(second):
            return False
        with open(first, "rb") as left, open(second, "rb") as right:
            while True:
                left_chunk = left.read(65536)
                if left_chunk != right.read(65536):
                    return False
                if not left_chunk:
                    return True
    except OSError:
        return False


def migrate_legacy_autosave(
    target_path: str = AUTOSAVE_PATH,
    legacy_path: str = LEGACY_AUTOSAVE_PATH,
    sample_path: str = SAMPLE_PATH,
) -> bool:
    """Move repo-local pre-1.3 transaction data into the user data directory.

    The bundled sample file is never migrated, so a fresh checkout still starts
    with an empty ledger. Returns True when a copy was made.
    """
    if os.path.abspath(target_path) == os.path.abspath(legacy_path):
        return False
    if os.path.dirname(os.path.abspath(target_path)) != os.path.abspath(USER_DATA_DIR):
        return False
    if os.path.exists(target_path) or not os.path.exists(legacy_path):
        return False
    if os.path.exists(sample_path) and _files_identical(legacy_path, sample_path):
        return False
    try:
        os.makedirs(os.path.dirname(target_path), exist_ok=True)
        shutil.move(legacy_path, target_path)
        return True
    except OSError:
        return False


def _migrate_legacy_settings(path: str) -> None:
    """Copy the old repo-local settings file once, when it exists."""
    if os.path.abspath(path) != os.path.abspath(SETTINGS_PATH):
        return
    if os.path.exists(path) or not os.path.exists(LEGACY_SETTINGS_PATH):
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        shutil.move(LEGACY_SETTINGS_PATH, path)
    except OSError:
        pass


def normalize_base_url(value: str) -> str:
    """Validate and normalize a custom API base URL.

    Remote endpoints must use HTTPS so the API key is never sent in clear
    text. Plain HTTP is allowed only for loopback hosts used by local
    proxies or servers. Values without a scheme are rejected instead of
    silently falling back to the default Gemini endpoint.
    """
    text = str(value or "").strip().rstrip("/")
    if not text:
        return ""
    parsed = urlsplit(text)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            "Base URL must start with https:// (or http:// for localhost only)."
        )
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "http" and host not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError(
            "Plain http:// is only allowed for localhost. Use https:// for remote endpoints."
        )
    return text


def _sniff_delimiter(sample: str) -> str:
    """Return the most likely CSV delimiter, falling back to a comma."""
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def _is_arabic_letter(char: str) -> bool:
    """Return True for letters in Arabic-script Unicode blocks."""
    if not char.isalpha():
        return False
    code = ord(char)
    return (
        0x0600 <= code <= 0x06FF
        or 0x0750 <= code <= 0x077F
        or 0x08A0 <= code <= 0x08FF
        or 0xFB50 <= code <= 0xFDFF
        or 0xFE70 <= code <= 0xFEFF
    )


def _arabic_letter_count(text: str) -> int:
    """Count Arabic-script letters for single-byte encoding detection."""
    return sum(1 for char in text if _is_arabic_letter(char))


def _longest_arabic_run(text: str) -> int:
    """Return the longest run of adjacent Arabic letters.

    Western text decoded as cp1256 produces isolated Arabic letters where the
    accented characters were, while real Arabic words form runs. This keeps a
    French or Spanish cp1252 file from being mistaken for Arabic.
    """
    longest = 0
    current = 0
    for char in text:
        if _is_arabic_letter(char):
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _decode_csv_bytes(raw: bytes) -> tuple[str, str]:
    """Decode CSV bytes, preferring UTF and detecting Arabic cp1256 text.

    cp1252 and cp1256 share many byte values. cp1256 is chosen only when it
    produces a meaningful amount of Arabic text, so Western accents still
    decode correctly.
    """
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig"), "utf-8-sig"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        pass

    cp1252_text: str | None = None
    try:
        cp1252_text = raw.decode("cp1252")
    except UnicodeDecodeError:
        pass

    try:
        cp1256_text = raw.decode("cp1256")
    except UnicodeDecodeError:
        cp1256_text = None
    if cp1256_text is not None:
        arabic = _arabic_letter_count(cp1256_text)
        latin = sum(1 for char in cp1256_text if char.isascii() and char.isalpha())
        if (
            arabic >= 8
            and _longest_arabic_run(cp1256_text) >= 2
            and arabic > max(7, latin * 0.1)
        ):
            return cp1256_text, "cp1256"

    if cp1252_text is not None:
        return cp1252_text, "cp1252"
    return raw.decode("latin-1"), "latin-1"


def read_csv_robust(path: str, cipher_key: bytes | None = None) -> pd.DataFrame:
    """Read a CSV with common encodings and delimiters.

    Transparently decrypts Finance Tracker encrypted files when ``cipher_key``
    is provided. Excel writes UTF-8 BOM files on Windows and uses a semicolon
    separator in many locales, so encoding alone is not enough: the delimiter
    is sniffed before parsing. A failed read raises instead of returning an
    empty frame.
    """
    raw = read_protected_bytes(path, cipher_key)
    text, _encoding = _decode_csv_bytes(raw)
    candidates = [_sniff_delimiter(text[:65536]), ",", ";", "\t", "|"]

    last_error: Exception | None = None
    best: pd.DataFrame | None = None
    for delimiter in dict.fromkeys(candidates):
        try:
            frame = pd.read_csv(io.StringIO(text), sep=delimiter)
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            last_error = exc
            continue
        if best is None or len(frame.columns) > len(best.columns):
            best = frame
        if len(best.columns) > 1:
            break
    if best is not None:
        return best
    if last_error is not None:
        raise last_error
    return pd.read_csv(io.StringIO(text))


def _unique_backup_path(backup_dir: str, stamp: str, label: str) -> str:
    safe_label = "".join(
        character for character in label if character.isalnum() or character in "-_"
    ).strip("-_") or "backup"
    base = f"finances-{stamp}-{safe_label}"
    candidate = os.path.join(backup_dir, f"{base}.csv")
    counter = 1
    while os.path.exists(candidate):
        candidate = os.path.join(backup_dir, f"{base}-{counter}.csv")
        counter += 1
    return candidate


def list_backups(backup_dir: str = BACKUP_DIR) -> list[str]:
    """Return backup CSV paths, newest first."""
    if not os.path.isdir(backup_dir):
        return []
    paths = [
        os.path.join(backup_dir, name)
        for name in os.listdir(backup_dir)
        if name.lower().endswith(".csv")
    ]

    def modified(path: str) -> float:
        try:
            return os.path.getmtime(path)
        except OSError:
            return 0.0

    paths.sort(key=modified, reverse=True)
    return paths


def prune_backups(backup_dir: str = BACKUP_DIR, keep: int = BACKUP_KEEP) -> None:
    """Keep only the most recent ``keep`` backups."""
    for path in list_backups(backup_dir)[max(keep, 0):]:
        try:
            os.remove(path)
        except OSError:
            pass


def create_backup_from_dataframe(
    df: pd.DataFrame,
    label: str = "manual",
    backup_dir: str = BACKUP_DIR,
    cipher_key: bytes | None = None,
) -> str:
    """Write a timestamped snapshot of ``df`` into the backup folder."""
    os.makedirs(backup_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = _unique_backup_path(backup_dir, stamp, label)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    write_protected_bytes(path, csv_bytes, cipher_key)
    prune_backups(backup_dir)
    return path


def create_backup_file(
    source_path: str = AUTOSAVE_PATH,
    label: str = "manual",
    backup_dir: str = BACKUP_DIR,
) -> str | None:
    """Copy an existing autosave file into the backup folder."""
    if not os.path.exists(source_path):
        return None
    os.makedirs(backup_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = _unique_backup_path(backup_dir, stamp, label)
    shutil.copy2(source_path, path)
    try:
        os.utime(path, None)
    except OSError:
        pass
    prune_backups(backup_dir)
    return path


def create_daily_backup(
    source_path: str = AUTOSAVE_PATH, backup_dir: str = BACKUP_DIR
) -> str | None:
    """Create at most one automatic backup per calendar day."""
    if not os.path.exists(source_path):
        return None
    os.makedirs(backup_dir, exist_ok=True)
    today = datetime.now().strftime("%Y%m%d")
    path = os.path.join(backup_dir, f"finances-{today}-daily.csv")
    if os.path.exists(path):
        return None
    shutil.copy2(source_path, path)
    try:
        # copy2 preserves the source timestamp; pruning sorts by modified time,
        # so stamp the fresh backup to keep it from being pruned immediately.
        os.utime(path, None)
    except OSError:
        pass
    prune_backups(backup_dir)
    return path


def quarantine_file(
    path: str, label: str = "corrupt", move: bool = True
) -> str | None:
    """Preserve a damaged data file beside the original.

    Renames the file by default so the application cannot overwrite it on the
    next autosave. Returns the preserved path, or ``None`` if it could not be
    copied or moved.
    """
    if not os.path.exists(path):
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    root, extension = os.path.splitext(path)
    extension = extension or ".csv"
    candidate = f"{root}.{label}-{stamp}{extension}"
    counter = 1
    while os.path.exists(candidate):
        candidate = f"{root}.{label}-{stamp}-{counter}{extension}"
        counter += 1
    try:
        if move:
            os.replace(path, candidate)
        else:
            shutil.copy2(path, candidate)
    except OSError:
        return None
    return candidate


COLUMNS = ["Date", "Type", "Category", "Account", "Transfer To", "Amount", "Description"]
DEFAULT_CATEGORY = "Other"
TRANSFER_CATEGORY = "Transfer"
TRANSACTION_TYPES = ("Income", "Expense", "Transfer")

# Common bank/export headers accepted in addition to the canonical names.
COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "Date": (
        "transaction date",
        "posted date",
        "posting date",
        "date posted",
        "value date",
    ),
    "Type": ("transaction type",),
    "Category": ("category name",),
    "Account": ("account name", "from account"),
    "Transfer To": ("to account", "transfer destination", "destination account"),
    "Amount": ("transaction amount",),
    "Description": ("memo", "details", "payee", "narrative", "note", "notes"),
}

DEFAULT_CATEGORIES = [
    "Salary",
    "Freelance",
    "Investment",
    "Food",
    "Transport",
    "Entertainment",
    "Bills",
    "Shopping",
    "Health",
    "Other",
]
DEFAULT_ACCOUNTS = ["Cash", "Bank", "Card"]
DEFAULT_BUDGETS: dict[str, float] = {
    "Food": 500.0,
    "Transport": 300.0,
    "Entertainment": 300.0,
    "Bills": 1000.0,
    "Shopping": 300.0,
    "Health": 200.0,
    "Other": 400.0,
}
DEFAULT_SAVINGS_GOAL = 5000.0


@dataclass
class AppSettings:
    """User-configurable categories, accounts, budgets, and savings goal.

    ``budgets`` holds the default monthly limits. ``monthly_budgets`` stores
    full per-month snapshots keyed by ``YYYY-MM``; months without an entry use
    the defaults. ``account_opening_balances`` stores each account's starting
    balance before the first recorded transaction.
    """

    categories: list[str] = field(default_factory=lambda: list(DEFAULT_CATEGORIES))
    accounts: list[str] = field(default_factory=lambda: list(DEFAULT_ACCOUNTS))
    budgets: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_BUDGETS))
    monthly_budgets: dict[str, dict[str, float]] = field(default_factory=dict)
    account_opening_balances: dict[str, float] = field(default_factory=dict)
    savings_goal: float = DEFAULT_SAVINGS_GOAL
    check_updates: bool = True
    app_lock_upgrade_prompted: bool = False
    window_width: int = 1340
    window_height: int = 840
    window_maximized: bool = False


@dataclass
class SettingsLoadResult:
    """Outcome of loading settings, including corrupt-file details."""

    settings: AppSettings
    error: str | None = None
    source_path: str = ""


def empty_dataframe() -> pd.DataFrame:
    """Return an empty transactions DataFrame with canonical dtypes."""
    return pd.DataFrame(
        {
            "Date": pd.Series(dtype="datetime64[ns]"),
            "Type": pd.Series(dtype="object"),
            "Category": pd.Series(dtype="object"),
            "Account": pd.Series(dtype="object"),
            "Transfer To": pd.Series(dtype="object"),
            "Amount": pd.Series(dtype="float64"),
            "Description": pd.Series(dtype="object"),
        }
    )


def format_currency(value: float) -> str:
    """Format a number as currency with the minus sign before the dollar symbol."""
    if not math.isfinite(value):
        return "$0.00"
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.2f}"


def format_currency_short(value: float) -> str:
    """Format currency while omitting redundant cents in dense tables."""
    return format_currency(value).removesuffix(".00")


def format_compact_currency(value: float) -> str:
    """Format large values compactly for narrow summary tables."""
    if not math.isfinite(value):
        return "$0"
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    if magnitude >= 1_000_000:
        return f"{sign}${magnitude / 1_000_000:.1f}M"
    if magnitude >= 1_000:
        return f"{sign}${magnitude / 1_000:.1f}k"
    return format_currency_short(value)


def ensure_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure canonical dtypes and backfill the Transfer To column."""
    if df.empty:
        return empty_dataframe()
    out = df.copy()
    if "Date" in out.columns and not pd.api.types.is_datetime64_any_dtype(out["Date"]):
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce")
    if "Amount" in out.columns and not pd.api.types.is_numeric_dtype(out["Amount"]):
        out["Amount"] = pd.to_numeric(out["Amount"], errors="coerce")
    if "Transfer To" not in out.columns:
        out["Transfer To"] = ""
    else:
        out["Transfer To"] = out["Transfer To"].astype("object").fillna("").astype(str).str.strip()
    return out


@dataclass(frozen=True)
class LoadReport:
    """Summary of a CSV load, including why rows were skipped."""

    total_rows: int
    loaded_rows: int
    dropped_rows: int
    reasons: dict[str, int]
    warnings: list[str] = field(default_factory=list)


def _row_drop_reasons(data: pd.DataFrame) -> tuple[pd.Series, dict[str, int]]:
    """Return a per-row reason label and a count of each distinct reason.

    A row with more than one problem is counted under the first reason in the
    fixed order below, so the reported counts always add up exactly.
    """
    reason = pd.Series("", index=data.index, dtype="object")
    unassigned = pd.Series(True, index=data.index)
    is_transfer = data["Type"] == TRANSFER_CATEGORY
    checks = (
        ("missing or invalid date", ~data["Date"].notna()),
        ("missing or invalid amount", ~data["Amount"].notna()),
        (
            "amount must be greater than zero",
            data["Amount"].notna() & ~(data["Amount"] > 0),
        ),
        ("unknown transaction type", ~data["Type"].isin(TRANSACTION_TYPES)),
        (
            "transfer needs a different destination account",
            is_transfer
            & ((data["Transfer To"] == "") | (data["Transfer To"] == data["Account"])),
        ),
    )
    for label, mask in checks:
        hit = unassigned & mask.fillna(False)
        reason.loc[hit] = label
        unassigned &= ~hit

    counts = reason.loc[reason != ""].value_counts()
    return reason, {str(key): int(value) for key, value in counts.items()}


_ARABIC_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)
_ARABIC_CURRENCY_TOKENS = (
    "ريال سعودي",
    "ریال سعودی",
    "ر.س.",
    "ر.س",
    "ريال",
    "ریال",
    "﷼",
    "د.إ",
    "د.ك",
    "ر.ع",
    "د.ب",
    "ج.م",
)
_CURRENCY_CODE_RE = re.compile(
    r"(?i)(?:SAR|SR|USD|EUR|GBP|JPY|CAD|AUD|AED|QAR|KWD|BHD|OMR|JOD|EGP)"
)
_BIDI_CONTROL_RE = re.compile(
    r"[\u061c\u200b\u200e\u200f\u202a-\u202e\u2066-\u2069]"
)


def _normalize_numeric_text(text: str) -> str:
    """Normalize Arabic-Indic digits and separators to ASCII."""
    text = text.translate(_ARABIC_DIGIT_TRANSLATION)
    text = (
        text.replace("\u066b", ".")
        .replace("\u066c", ",")
        .replace("\u060c", ",")
        .replace("\u2212", "-")
    )
    return _BIDI_CONTROL_RE.sub("", text)


def _normalize_amount_text(value: Any) -> tuple[str, bool] | None:
    """Strip currency decoration and return ``(digits, negative)``.

    ``None`` means the value is blank, non-numeric, or otherwise unusable.
    """
    if isinstance(value, bool) or value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in ("nan", "none", "null"):
        return None

    negative = False
    parenthesized = text.startswith("(") and text.endswith(")")
    if parenthesized:
        negative = True
        text = text[1:-1].strip()

    text = _normalize_numeric_text(text)
    for marker in ("$", "€", "£", "¥"):
        text = text.replace(marker, "")
    for token in _ARABIC_CURRENCY_TOKENS:
        text = text.replace(token, "")
    text = _CURRENCY_CODE_RE.sub("", text)
    text = text.replace("\u00a0", "").replace("'", "").replace("’", "")
    text = "".join(text.split())

    if text.startswith("-"):
        negative = True
        text = text[1:]
    elif text.startswith("+"):
        text = text[1:]
    if text.endswith("-"):
        negative = True
        text = text[:-1]

    if not text or not re.fullmatch(r"[0-9.,]+", text):
        return None
    return text, negative


def _is_leading_zero(part: str) -> bool:
    """Return True when a numeric part has no non-zero integer digits."""
    return not part.strip("0")


def parse_amount_with_hint(
    value: Any, prefer_decimal: str | None = None
) -> tuple[float | None, str | None]:
    """Parse a currency value, reporting ambiguous thousands separators.

    ``prefer_decimal`` may be ``","`` or ``"."`` when the rest of the column
    makes the file's decimal separator clear. The returned hint is ``"comma"``
    or ``"dot"`` when a 3-digit group could have been either thousands or
    decimals, and ``None`` otherwise.
    """
    if isinstance(value, bool) or value is None:
        return None, None
    if isinstance(value, (int, float)):
        amount = float(value)
        return (amount, None) if math.isfinite(amount) else (None, None)

    normalized = _normalize_amount_text(value)
    if normalized is None:
        return None, None
    text, negative = normalized
    hint: str | None = None

    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            cleaned = text.replace(".", "").replace(",", ".")
        else:
            cleaned = text.replace(",", "")
    elif "," in text:
        parts = text.split(",")
        if len(parts) > 2:
            # 1,234,567 - every comma is a thousands separator.
            cleaned = "".join(parts)
        else:
            left, right = parts
            if _is_leading_zero(left) and right:
                # A zero integer part cannot be a thousands group: 0,500 is 0.5.
                cleaned = f"0.{right}"
            elif len(right) == 3 and 1 <= len(left) <= 3:
                hint = "comma"
                if prefer_decimal == ",":
                    cleaned = f"{left}.{right}"
                else:
                    cleaned = f"{left}{right}"
            else:
                cleaned = f"{left}.{right}"
    elif "." in text:
        parts = text.split(".")
        if len(parts) > 2:
            # 1.234.567 - every dot is a thousands separator.
            cleaned = "".join(parts)
        else:
            left, right = parts
            if _is_leading_zero(left) and right:
                cleaned = f"0.{right}"
            elif len(right) == 3 and 1 <= len(left) <= 3:
                hint = "dot"
                if prefer_decimal == ",":
                    cleaned = f"{left}{right}"
                else:
                    cleaned = f"{left}.{right}"
            else:
                cleaned = text
    else:
        cleaned = text

    try:
        amount = float(cleaned)
    except ValueError:
        return None, hint
    if not math.isfinite(amount):
        return None, hint
    return (-amount if negative else amount), hint


def parse_amount(value: Any) -> float | None:
    """Parse a positive or negative currency value such as ``$1,234.50``.

    Handles decimal commas (``12,50``), European groups (``1.234,50``), and
    parentheses for negatives. Returns ``None`` for booleans, blanks,
    non-numeric text, or non-finite values.
    """
    amount, _hint = parse_amount_with_hint(value)
    return amount


def _amount_separator_preference(series: pd.Series) -> tuple[str | None, bool]:
    """Infer the decimal separator used by an amount column.

    Returns ``(separator, mixed)``. ``mixed`` is True when the column contains
    clear evidence for both comma and dot decimals.
    """
    comma_evidence = 0
    dot_evidence = 0
    for value in series:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            continue
        normalized = _normalize_amount_text(value)
        if normalized is None:
            continue
        text, _negative = normalized
        commas = text.count(",")
        dots = text.count(".")
        if commas and dots:
            if text.rfind(",") > text.rfind("."):
                comma_evidence += 1
            else:
                dot_evidence += 1
        elif commas == 1:
            left, right = text.split(",", 1)
            if (_is_leading_zero(left) and right) or len(right) in (1, 2):
                comma_evidence += 1
        elif dots == 1:
            left, right = text.split(".", 1)
            if (_is_leading_zero(left) and right) or len(right) in (1, 2):
                dot_evidence += 1

    if comma_evidence and dot_evidence:
        return None, True
    if comma_evidence:
        return ",", False
    if dot_evidence:
        return ".", False
    return None, False


def _parse_amount_series(series: pd.Series) -> tuple[pd.Series, list[str]]:
    """Parse an amount column and describe any ambiguous separator choices."""
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
        series
    ):
        return pd.to_numeric(series, errors="coerce").astype(float), []

    preference, mixed = _amount_separator_preference(series)
    amounts: list[float | None] = []
    ambiguous_comma = 0
    ambiguous_dot = 0
    for value in series:
        amount, hint = parse_amount_with_hint(value, prefer_decimal=preference)
        if hint == "comma":
            ambiguous_comma += 1
        elif hint == "dot":
            ambiguous_dot += 1
        amounts.append(amount)

    warnings: list[str] = []
    if mixed:
        warnings.append(
            "The Amount column mixes comma and decimal-point formats. Values "
            "were interpreted individually; check the imported totals."
        )
    # Only report 3-digit groups when the column gives no evidence about its
    # decimal separator. Otherwise the choice is already clear and warning on
    # ordinary thousands separators would make every US import look suspicious.
    if preference is None and ambiguous_comma:
        warnings.append(
            f"{ambiguous_comma} amount(s) like 1,234 were read as thousands "
            "(1234.00). If your file uses a decimal comma, export two "
            "decimals (12,50) or use a decimal point."
        )
    if preference is None and ambiguous_dot:
        warnings.append(
            f"{ambiguous_dot} amount(s) like 1.234 were read as 1.234. If "
            "they mean 1234, export two decimals or use a decimal comma."
        )

    return pd.Series(amounts, index=series.index, dtype="float64"), warnings


_DATE_PARTS_RE = re.compile(
    r"^(?P<first>\d{1,2})(?P<sep>[./-])(?P<second>\d{1,2})(?P=sep)"
    r"(?P<year>\d{4}|\d{2})(?P<suffix>.*)$"
)


def _parse_date_series(series: pd.Series) -> tuple[pd.Series, list[str]]:
    """Parse dates consistently and warn about ambiguous day/month orders."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce"), []

    values = [str(value).strip() for value in series]
    day_evidence = 0
    month_evidence = 0
    ambiguous = 0
    for value in values:
        match = _DATE_PARTS_RE.match(value)
        if match is None:
            continue
        first = int(match.group("first"))
        second = int(match.group("second"))
        if first > 12 and second <= 12:
            day_evidence += 1
        elif second > 12 and first <= 12:
            month_evidence += 1
        elif first <= 12 and second <= 12:
            ambiguous += 1

    mixed = bool(day_evidence and month_evidence)
    if mixed:
        day_first = day_evidence >= month_evidence
    elif day_evidence:
        day_first = True
    else:
        # Preserve the historical month-first reading when the column does not
        # contain a value such as 13/04/2026 that makes the order explicit.
        day_first = False

    normalized: list[str] = []
    for value in values:
        match = _DATE_PARTS_RE.match(value)
        if match is None:
            normalized.append(value)
            continue
        first = int(match.group("first"))
        second = int(match.group("second"))
        year_text = match.group("year")
        suffix = match.group("suffix")
        if first > 31 or second > 31:
            normalized.append(value)
            continue

        if first > 12:
            day, month = first, second
        elif second > 12:
            day, month = second, first
        elif day_first:
            day, month = first, second
        else:
            day, month = second, first

        if not (1 <= day <= 31 and 1 <= month <= 12):
            normalized.append(value)
            continue
        if len(year_text) == 2:
            short_year = int(year_text)
            year = 2000 + short_year if short_year <= 68 else 1900 + short_year
        else:
            year = int(year_text)
        normalized.append(f"{year:04d}-{month:02d}-{day:02d}{suffix}")

    parsed = pd.to_datetime(
        pd.Series(normalized, index=series.index),
        errors="coerce",
        format="mixed",
    )

    warnings: list[str] = []
    if mixed:
        order = "day-first" if day_first else "month-first"
        warnings.append(
            "The Date column mixes day-first and month-first values. "
            f"Ambiguous dates were read {order}; export dates as YYYY-MM-DD "
            "to make the order explicit."
        )
    elif ambiguous and not day_evidence and not month_evidence:
        warnings.append(
            f"{ambiguous} date(s) such as 03/04/2026 are ambiguous; they were "
            "read as month-first (03/04/2026 becomes March 4). Export dates "
            "as YYYY-MM-DD to make the order explicit."
        )
    return parsed, warnings


def normalize_dataframe_with_report(
    df: pd.DataFrame, default_account: str = "Cash"
) -> tuple[pd.DataFrame, LoadReport]:
    """Validate and normalize imported transaction data.

    Returns ``(normalized_df, report)`` where the report records the total,
    loaded, and dropped row counts plus a breakdown of why rows were skipped.
    """
    renamed = df.copy()
    renamed.columns = [str(col).strip() for col in renamed.columns]
    col_lookup = {col.lower(): col for col in renamed.columns}
    canonical_map = {}
    for canonical in COLUMNS:
        match = col_lookup.get(canonical.lower())
        if match and match != canonical:
            canonical_map[match] = canonical
    if canonical_map:
        renamed = renamed.rename(columns=canonical_map)

    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in renamed.columns:
            continue
        for alias in aliases:
            source = col_lookup.get(alias)
            if source is not None and source in renamed.columns:
                renamed = renamed.rename(columns={source: canonical})
                break

    required = {"Date", "Type", "Amount"}
    missing = required.difference(renamed.columns)
    if missing:
        raise ValueError(f"CSV must include: {', '.join(sorted(missing))}.")

    total_rows = len(renamed)
    data = renamed.copy()
    warnings: list[str] = []
    data["Amount"], amount_warnings = _parse_amount_series(data["Amount"])
    warnings.extend(amount_warnings)
    data["Date"], date_warnings = _parse_date_series(data["Date"])
    warnings.extend(date_warnings)
    data["Type"] = data["Type"].astype(str).str.strip().str.title()

    fallback_account = default_account.strip() or "Default"
    if "Account" not in data.columns:
        data["Account"] = fallback_account
    else:
        data["Account"] = (
            data["Account"]
            .astype("object")
            .fillna(fallback_account)
            .astype(str)
            .str.strip()
        )
    data.loc[data["Account"].isin(["", "nan", "None"]), "Account"] = fallback_account

    if "Transfer To" not in data.columns:
        data["Transfer To"] = ""
    else:
        data["Transfer To"] = (
            data["Transfer To"].astype("object").fillna("").astype(str).str.strip()
        )
    data.loc[data["Transfer To"].isin(["nan", "None"]), "Transfer To"] = ""

    reason, reasons = _row_drop_reasons(data)
    data = data.loc[reason == ""].copy()
    data["Amount"] = data["Amount"].astype(float)

    if "Category" not in data.columns:
        data["Category"] = DEFAULT_CATEGORY
    else:
        data["Category"] = (
            data["Category"]
            .astype("object")
            .fillna(DEFAULT_CATEGORY)
            .astype(str)
            .str.strip()
        )
    data.loc[data["Category"].isin(["", "nan", "None"]), "Category"] = DEFAULT_CATEGORY
    data.loc[data["Type"] == TRANSFER_CATEGORY, "Category"] = TRANSFER_CATEGORY
    data.loc[data["Type"] != TRANSFER_CATEGORY, "Transfer To"] = ""

    if "Description" not in data.columns:
        data["Description"] = ""
    else:
        data["Description"] = data["Description"].astype("object").fillna("").astype(str).str.strip()
    data.loc[data["Description"].isin(["nan", "None"]), "Description"] = ""

    normalized = data.loc[:, COLUMNS].reset_index(drop=True)
    report = LoadReport(
        total_rows=total_rows,
        loaded_rows=len(normalized),
        dropped_rows=total_rows - len(normalized),
        reasons=reasons,
        warnings=warnings,
    )
    return normalized, report


def normalize_dataframe(
    df: pd.DataFrame, default_account: str = "Cash"
) -> tuple[pd.DataFrame, int]:
    """Validate and normalize imported transaction data.

    Returns a tuple of ``(normalized_df, dropped_row_count)``.
    """
    normalized, report = normalize_dataframe_with_report(df, default_account)
    return normalized, report.dropped_rows


def merge_transactions(
    existing_df: pd.DataFrame, new_df: pd.DataFrame, deduplicate: bool = True
) -> tuple[pd.DataFrame, int, int]:
    """Merge new transactions into ``existing_df``.

    Duplicate detection is multiplicity-aware: an incoming row is skipped only
    when the existing ledger already contains the same number of identical
    rows. Two genuinely identical purchases on the same day are therefore both
    kept, instead of collapsing into one.

    Returns ``(merged_df, added_count, skipped_duplicates_count)``.
    """
    if new_df.empty:
        return existing_df.copy(), 0, 0

    if existing_df.empty or not deduplicate:
        merged = pd.concat([existing_df, new_df], ignore_index=True)
        return merged, len(new_df), 0

    existing_counts = Counter(_row_keys(existing_df))
    keep_indices: list[int] = []
    skipped = 0
    for idx, key in zip(new_df.index, _row_keys(new_df)):
        if existing_counts[key] > 0:
            existing_counts[key] -= 1
            skipped += 1
        else:
            keep_indices.append(idx)

    to_add = new_df.loc[keep_indices]
    merged = (
        pd.concat([existing_df, to_add], ignore_index=True)
        if not to_add.empty
        else existing_df.copy()
    )
    return merged, len(to_add), skipped


def _row_keys(df: pd.DataFrame) -> list[tuple[str, str, str, str, str, float, str]]:
    """Build deterministic comparison keys for exact-duplicate detection."""
    dates = pd.to_datetime(df["Date"], errors="coerce").dt.strftime("%Y-%m-%d").fillna("")
    transfer_to = (
        df["Transfer To"].astype("object").fillna("").astype(str)
        if "Transfer To" in df.columns
        else pd.Series("", index=df.index, dtype="object")
    )
    keys: list[tuple[str, str, str, str, str, float, str]] = []
    for d, t, c, a, dest, amt, desc in zip(
        dates,
        df["Type"].astype(str),
        df["Category"].astype(str),
        df["Account"].astype(str),
        transfer_to,
        pd.to_numeric(df["Amount"], errors="coerce").fillna(0.0).round(2),
        df["Description"].astype(str),
    ):
        keys.append((d, t, c, a, str(dest), float(amt), desc))
    return keys


def to_cents(value: float) -> int:
    """Convert a currency amount to integer cents, ignoring float noise."""
    try:
        amount = float(value)
        if not math.isfinite(amount):
            return 0
        return round(amount * 100)
    except (TypeError, ValueError, OverflowError):
        return 0


def filter_transactions(
    df: pd.DataFrame,
    search: str = "",
    tx_type: str = "All",
    category: str = "All",
    account: str = "All",
    date_from: pd.Timestamp | None = None,
    date_to: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Return rows matching the provided filter criteria, preserving original indices."""
    if df.empty:
        return df.copy()

    mask = pd.Series(True, index=df.index)

    if tx_type and tx_type != "All":
        mask &= df["Type"] == tx_type
    if category and category != "All":
        mask &= df["Category"] == category
    if account and account != "All":
        transfer_to = (
            df["Transfer To"].astype("object").fillna("").astype(str)
            if "Transfer To" in df.columns
            else pd.Series("", index=df.index, dtype="object")
        )
        mask &= (df["Account"] == account) | (transfer_to == account)

    dates = pd.to_datetime(df["Date"], errors="coerce")
    if date_from is not None:
        mask &= dates >= pd.Timestamp(date_from).normalize()
    if date_to is not None:
        end_exclusive = pd.Timestamp(date_to).normalize() + pd.Timedelta(days=1)
        mask &= dates < end_exclusive

    query = search.strip().lower()
    if query:
        haystack = (
            df["Description"].astype("object").fillna("").astype(str).str.lower()
            + " "
            + df["Category"].astype("object").fillna("").astype(str).str.lower()
            + " "
            + df["Account"].astype("object").fillna("").astype(str).str.lower()
            + " "
            + (
                df["Transfer To"].astype("object").fillna("").astype(str).str.lower()
                if "Transfer To" in df.columns
                else ""
            )
            + " "
            + df["Amount"].fillna(0).astype(str).str.lower()
        )
        mask &= haystack.str.contains(query, regex=False)

    return df.loc[mask].copy()


def compute_totals(df: pd.DataFrame) -> tuple[float, float, float, float]:
    """Return ``(income, expenses, net_savings, savings_rate_pct)``."""
    if df.empty:
        return 0.0, 0.0, 0.0, 0.0
    amounts = pd.to_numeric(df["Amount"], errors="coerce").fillna(0.0)
    income = float(amounts.loc[df["Type"] == "Income"].sum())
    expense = float(amounts.loc[df["Type"] == "Expense"].sum())
    savings = income - expense
    rate = (savings / income * 100.0) if income > 0 else 0.0
    return income, expense, savings, rate


def available_months(df: pd.DataFrame) -> list[str]:
    """Return sorted ``YYYY-MM`` periods present in the dataset, newest first."""
    if df.empty:
        return []
    dates = pd.to_datetime(df["Date"], errors="coerce").dropna()
    if dates.empty:
        return []
    periods = dates.dt.to_period("M").astype(str).unique().tolist()
    return sorted(periods, reverse=True)


def slice_by_month(df: pd.DataFrame, month: str | None) -> pd.DataFrame:
    """Filter ``df`` to a specific ``YYYY-MM`` month when provided."""
    if df.empty or not month or month == "All Time":
        return df.copy()
    dates = pd.to_datetime(df["Date"], errors="coerce")
    mask = dates.dt.to_period("M").astype(str) == month
    return df.loc[mask].copy()


def compute_budget_progress(
    df: pd.DataFrame, budgets: dict[str, float], month: str | None = None
) -> list[dict[str, Any]]:
    """Return budget vs actual metrics sorted by spend ratio descending."""
    scoped = slice_by_month(df, month)
    expenses = scoped.loc[scoped["Type"] == "Expense"] if not scoped.empty else scoped
    spent_by_cat: dict[str, float] = {}
    if not expenses.empty:
        grouped = expenses.groupby("Category")["Amount"].sum()
        spent_by_cat = {str(k): float(v) for k, v in grouped.items()}

    rows: list[dict[str, Any]] = []
    all_categories = sorted(set(budgets.keys()) | set(spent_by_cat.keys()))
    for cat in all_categories:
        limit_cents = to_cents(budgets.get(cat, 0.0))
        spent_cents = to_cents(spent_by_cat.get(cat, 0.0))
        if limit_cents <= 0 and spent_cents <= 0:
            continue
        limit = limit_cents / 100.0
        spent = spent_cents / 100.0
        remaining = (limit_cents - spent_cents) / 100.0
        pct = (
            (spent_cents / limit_cents * 100.0)
            if limit_cents > 0
            else (100.0 if spent_cents > 0 else 0.0)
        )
        if limit_cents <= 0:
            status = "No Budget"
        elif spent_cents > limit_cents:
            status = "Over Budget"
        elif pct >= 85.0:
            status = "Near Limit"
        else:
            status = "On Track"
        rows.append(
            {
                "category": cat,
                "spent": spent,
                "limit": limit,
                "remaining": remaining,
                "percent": pct,
                "status": status,
            }
        )

    rows.sort(key=lambda item: (item["limit"] <= 0, -item["percent"], -item["spent"]))
    return rows


def budget_limits_for_month(settings: AppSettings, month: str | None) -> dict[str, float]:
    """Return the effective category limits for a ``YYYY-MM`` month.

    A month with a saved snapshot uses exactly those limits. Otherwise the
    default monthly limits apply, so new months start from the user's defaults.
    """
    if month and month != "All Time":
        custom = settings.monthly_budgets.get(month)
        if custom is not None:
            return dict(custom)
    return dict(settings.budgets)


def compute_account_balances(
    df: pd.DataFrame,
    opening_balances: dict[str, float] | None = None,
    as_of: pd.Timestamp | str | None = None,
) -> list[dict[str, Any]]:
    """Return per-account activity and a true balance.

    ``balance`` includes the account's opening balance plus all income,
    expenses, and transfers through ``as_of`` (inclusive). ``net`` remains
    income minus expenses for callers that only want cash flow.
    """
    opening: dict[str, float] = {}
    for key, value in (opening_balances or {}).items():
        try:
            amount = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(amount):
            opening[str(key)] = amount

    work = df.copy()
    if not work.empty:
        work["Amount"] = pd.to_numeric(work["Amount"], errors="coerce").fillna(0.0)
        if as_of is not None:
            dates = pd.to_datetime(work["Date"], errors="coerce")
            cutoff = pd.Timestamp(as_of).normalize() + pd.Timedelta(days=1)
            work = work.loc[dates < cutoff].copy()

    accounts: set[str] = {name for name in opening if name}
    if not work.empty:
        accounts.update(work["Account"].dropna().astype(str))
        if "Transfer To" in work.columns:
            transfers = work.loc[work["Type"] == TRANSFER_CATEGORY, "Transfer To"]
            accounts.update(transfers.dropna().astype(str))

    results: list[dict[str, Any]] = []
    for account in accounts:
        if not account:
            continue
        group = work.loc[work["Account"] == account] if not work.empty else work
        inc = (
            float(group.loc[group["Type"] == "Income", "Amount"].sum())
            if not group.empty
            else 0.0
        )
        exp = (
            float(group.loc[group["Type"] == "Expense", "Amount"].sum())
            if not group.empty
            else 0.0
        )
        transfers_out = (
            float(group.loc[group["Type"] == TRANSFER_CATEGORY, "Amount"].sum())
            if not group.empty
            else 0.0
        )
        transfers_in = 0.0
        if not work.empty and "Transfer To" in work.columns:
            incoming = work.loc[
                (work["Type"] == TRANSFER_CATEGORY) & (work["Transfer To"] == account)
            ]
            transfers_in = float(incoming["Amount"].sum()) if not incoming.empty else 0.0
        balance = opening.get(account, 0.0) + inc - exp - transfers_out + transfers_in
        results.append(
            {
                "account": account,
                "income": inc,
                "expense": exp,
                "net": inc - exp,
                "transfers_in": transfers_in,
                "transfers_out": transfers_out,
                "balance": balance,
                "count": len(group),
            }
        )
    results.sort(key=lambda item: (-item["balance"], item["account"].lower()))
    return results


def referenced_accounts(df: pd.DataFrame) -> set[str]:
    """Return account names referenced as a source or transfer destination."""
    names: set[str] = set()
    if df.empty:
        return names
    names.update(str(name) for name in df["Account"].dropna())
    if "Transfer To" in df.columns:
        names.update(str(name) for name in df["Transfer To"].dropna())
    names.discard("")
    names.discard("nan")
    return names


def rename_account_references(
    df: pd.DataFrame,
    opening_balances: dict[str, float] | None,
    renames: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Apply account renames to transactions, transfers, and opening balances."""
    out = df.copy()
    if renames:
        if "Account" in out.columns:
            out["Account"] = out["Account"].replace(renames)
        if "Transfer To" in out.columns:
            out["Transfer To"] = out["Transfer To"].replace(renames)

    balances: dict[str, float] = {}
    for name, value in (opening_balances or {}).items():
        try:
            amount = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(amount):
            continue
        target = renames.get(str(name), str(name))
        balances[target] = balances.get(target, 0.0) + amount
    return out, balances


def rename_category_references(
    df: pd.DataFrame,
    default_budgets: dict[str, float],
    monthly_budgets: dict[str, dict[str, float]],
    renames: dict[str, str],
) -> tuple[pd.DataFrame, dict[str, float], dict[str, dict[str, float]]]:
    """Apply category renames to transactions, default budgets, and monthly snapshots."""
    out = df.copy()
    if renames and not out.empty and "Category" in out.columns:
        out["Category"] = out["Category"].replace(renames)

    new_defaults = dict(default_budgets)
    new_monthly = {month: dict(limits) for month, limits in monthly_budgets.items()}
    if renames:
        for limits in (new_defaults, *new_monthly.values()):
            for old_name, new_name in renames.items():
                if old_name in limits:
                    limits[new_name] = limits.pop(old_name)
    return out, new_defaults, new_monthly


def _clean_names(values: Any, fallback: list[str]) -> list[str]:
    """Normalize a list of category/account names, removing blanks and duplicates."""
    if not isinstance(values, list):
        return list(fallback)
    cleaned: list[str] = []
    seen: set[str] = set()
    for value in values:
        name = str(value).strip()
        if name and name not in seen:
            seen.add(name)
            cleaned.append(name)
    return cleaned or list(fallback)


def _clean_budgets(raw: Any) -> dict[str, float]:
    """Sanitize a category-to-limit mapping from persisted settings."""
    budgets: dict[str, float] = {}
    if isinstance(raw, dict):
        for key, val in raw.items():
            name = str(key).strip()
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if name and name != TRANSFER_CATEGORY and math.isfinite(num) and num >= 0:
                budgets[name] = num
    return budgets


def _clean_opening_balances(raw: Any) -> dict[str, float]:
    """Sanitize account-to-opening-balance values from persisted settings."""
    balances: dict[str, float] = {}
    if isinstance(raw, dict):
        for key, val in raw.items():
            name = str(key).strip()
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if name and math.isfinite(num):
                balances[name] = num
    return balances


def _is_month_key(value: str) -> bool:
    """Return True for a valid ``YYYY-MM`` period key."""
    if len(value) != 7 or value[4] != "-":
        return False
    year, month = value[:4], value[5:]
    return year.isdigit() and month.isdigit() and 1 <= int(month) <= 12


def _clean_window_dimension(value: Any, default: int, minimum: int) -> int:
    """Return a sane saved window dimension, falling back to the default."""
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    if minimum <= number <= 20000:
        return number
    return default


def load_settings_with_report(
    path: str | None = None, cipher_key: bytes | None = None
) -> SettingsLoadResult:
    """Load persisted settings and report an unreadable file.

    A missing file is not an error; it simply yields defaults. A file that
    exists but cannot be parsed as a JSON object returns an error so the caller
    can preserve it before anything overwrites the original.

    The default path is resolved at call time so changing the data directory
    before startup (or in tests) does not require re-importing the module.
    """
    target = SETTINGS_PATH if path is None else path
    _migrate_legacy_settings(target)
    defaults = AppSettings()
    if not os.path.exists(target):
        return SettingsLoadResult(defaults, source_path=target)
    try:
        raw_bytes = read_protected_bytes(target, cipher_key)
        raw = json.loads(raw_bytes.decode("utf-8-sig"))
        if not isinstance(raw, dict):
            raise TypeError("Settings file must contain a JSON object.")
    except Exception as exc:  # noqa: BLE001 - caller preserves the file
        return SettingsLoadResult(
            defaults,
            error=f"{type(exc).__name__}: {exc}",
            source_path=target,
        )

    categories = _clean_names(raw.get("categories", defaults.categories), defaults.categories)
    categories = [name for name in categories if name != TRANSFER_CATEGORY]
    if not categories:
        categories = list(defaults.categories)
    accounts = _clean_names(raw.get("accounts", defaults.accounts), defaults.accounts)

    budgets = _clean_budgets(raw.get("budgets", defaults.budgets))
    if not budgets:
        budgets = dict(defaults.budgets)

    monthly_budgets: dict[str, dict[str, float]] = {}
    raw_monthly = raw.get("monthly_budgets", {})
    if isinstance(raw_monthly, dict):
        for key, value in raw_monthly.items():
            month = str(key).strip()
            if not _is_month_key(month) or not isinstance(value, dict):
                continue
            monthly_budgets[month] = _clean_budgets(value)

    account_opening_balances = _clean_opening_balances(
        raw.get("account_opening_balances", {})
    )

    try:
        goal = float(raw.get("savings_goal", defaults.savings_goal))
        if not math.isfinite(goal) or goal <= 0:
            goal = defaults.savings_goal
    except (TypeError, ValueError):
        goal = defaults.savings_goal

    window_width = _clean_window_dimension(
        raw.get("window_width", defaults.window_width), defaults.window_width, 1080
    )
    window_height = _clean_window_dimension(
        raw.get("window_height", defaults.window_height), defaults.window_height, 700
    )
    window_maximized = raw.get("window_maximized", defaults.window_maximized)
    if not isinstance(window_maximized, bool):
        window_maximized = defaults.window_maximized

    check_updates = raw.get("check_updates", defaults.check_updates)
    if not isinstance(check_updates, bool):
        check_updates = defaults.check_updates

    app_lock_upgrade_prompted = raw.get(
        "app_lock_upgrade_prompted", defaults.app_lock_upgrade_prompted
    )
    if not isinstance(app_lock_upgrade_prompted, bool):
        app_lock_upgrade_prompted = defaults.app_lock_upgrade_prompted

    settings = AppSettings(
        categories=categories,
        accounts=accounts,
        budgets=budgets,
        monthly_budgets=monthly_budgets,
        account_opening_balances=account_opening_balances,
        savings_goal=goal,
        check_updates=check_updates,
        app_lock_upgrade_prompted=app_lock_upgrade_prompted,
        window_width=window_width,
        window_height=window_height,
        window_maximized=window_maximized,
    )
    return SettingsLoadResult(settings, source_path=target)


def load_settings(
    path: str | None = None, cipher_key: bytes | None = None
) -> AppSettings:
    """Load persisted settings, falling back to defaults if missing or corrupt."""
    return load_settings_with_report(path, cipher_key=cipher_key).settings


def save_settings(
    settings: AppSettings,
    path: str | None = None,
    cipher_key: bytes | None = None,
) -> None:
    """Persist user settings to disk as formatted JSON using an atomic replace."""
    target = SETTINGS_PATH if path is None else path
    payload = {
        "categories": settings.categories,
        "accounts": settings.accounts,
        "budgets": settings.budgets,
        "monthly_budgets": settings.monthly_budgets,
        "account_opening_balances": settings.account_opening_balances,
        "savings_goal": settings.savings_goal,
        "check_updates": settings.check_updates,
        "app_lock_upgrade_prompted": settings.app_lock_upgrade_prompted,
        "window_width": settings.window_width,
        "window_height": settings.window_height,
        "window_maximized": settings.window_maximized,
    }
    encoded = json.dumps(payload, indent=2).encode("utf-8")
    write_protected_bytes(target, encoded, cipher_key)
