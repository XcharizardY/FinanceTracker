"""Data normalization, filtering, analytics, and persistence helpers."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
AUTOSAVE_PATH = os.path.join(DATA_DIR, "autosave.csv")
SETTINGS_PATH = os.path.join(DATA_DIR, "settings.json")
LOGO_PATH = os.path.join(PROJECT_ROOT, "assets", "FinanceTracker.png")

COLUMNS = ["Date", "Type", "Category", "Account", "Transfer To", "Amount", "Description"]
DEFAULT_CATEGORY = "Other"
TRANSFER_CATEGORY = "Transfer"
TRANSACTION_TYPES = ("Income", "Expense", "Transfer")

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
        out["Transfer To"] = out["Transfer To"].fillna("").astype(str).str.strip()
    return out


def normalize_dataframe(
    df: pd.DataFrame, default_account: str = "Cash"
) -> tuple[pd.DataFrame, int]:
    """Validate and normalize imported transaction data.

    Returns a tuple of ``(normalized_df, dropped_row_count)``.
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

    required = {"Date", "Type", "Amount"}
    missing = required.difference(renamed.columns)
    if missing:
        raise ValueError(f"CSV must include: {', '.join(sorted(missing))}.")

    total_rows = len(renamed)
    data = renamed.copy()
    data["Amount"] = pd.to_numeric(data["Amount"], errors="coerce")
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["Type"] = data["Type"].astype(str).str.strip().str.title()

    fallback_account = default_account.strip() or "Default"
    if "Account" not in data.columns:
        data["Account"] = fallback_account
    else:
        data["Account"] = (
            data["Account"].fillna(fallback_account).astype(str).str.strip()
        )
    data.loc[data["Account"].isin(["", "nan", "None"]), "Account"] = fallback_account

    if "Transfer To" not in data.columns:
        data["Transfer To"] = ""
    else:
        data["Transfer To"] = (
            data["Transfer To"].fillna("").astype(str).str.strip()
        )
    data.loc[data["Transfer To"].isin(["nan", "None"]), "Transfer To"] = ""

    is_transfer = data["Type"] == TRANSFER_CATEGORY
    valid_mask = (
        data["Type"].isin(TRANSACTION_TYPES)
        & data["Date"].notna()
        & data["Amount"].notna()
        & (data["Amount"] > 0)
        & (
            ~is_transfer
            | (
                (data["Transfer To"] != "")
                & (data["Transfer To"] != data["Account"])
            )
        )
    )
    data = data.loc[valid_mask].copy()
    data["Amount"] = data["Amount"].astype(float)

    if "Category" not in data.columns:
        data["Category"] = DEFAULT_CATEGORY
    else:
        data["Category"] = (
            data["Category"].fillna(DEFAULT_CATEGORY).astype(str).str.strip()
        )
    data.loc[data["Category"].isin(["", "nan", "None"]), "Category"] = DEFAULT_CATEGORY
    data.loc[data["Type"] == TRANSFER_CATEGORY, "Category"] = TRANSFER_CATEGORY
    data.loc[data["Type"] != TRANSFER_CATEGORY, "Transfer To"] = ""

    if "Description" not in data.columns:
        data["Description"] = ""
    else:
        data["Description"] = data["Description"].fillna("").astype(str).str.strip()
    data.loc[data["Description"].isin(["nan", "None"]), "Description"] = ""

    normalized = data.loc[:, COLUMNS].reset_index(drop=True)
    dropped = total_rows - len(normalized)
    return normalized, dropped


def merge_transactions(
    existing_df: pd.DataFrame, new_df: pd.DataFrame, deduplicate: bool = True
) -> tuple[pd.DataFrame, int, int]:
    """Merge new transactions into ``existing_df``.

    Returns ``(merged_df, added_count, skipped_duplicates_count)``.
    """
    if new_df.empty:
        return existing_df.copy(), 0, 0

    if existing_df.empty:
        if deduplicate:
            deduped = _drop_exact_duplicates(new_df)
            skipped = len(new_df) - len(deduped)
            return deduped.reset_index(drop=True), len(deduped), skipped
        return new_df.reset_index(drop=True), len(new_df), 0

    if not deduplicate:
        merged = pd.concat([existing_df, new_df], ignore_index=True)
        return merged, len(new_df), 0

    existing_keys = set(_row_keys(existing_df))
    keep_indices: list[int] = []
    skipped = 0
    for idx, key in zip(new_df.index, _row_keys(new_df)):
        if key in existing_keys:
            skipped += 1
        else:
            existing_keys.add(key)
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
        df["Transfer To"].fillna("").astype(str)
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


def _drop_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    seen: set[tuple[str, str, str, str, str, float, str]] = set()
    keep: list[int] = []
    for idx, key in zip(df.index, _row_keys(df)):
        if key not in seen:
            seen.add(key)
            keep.append(idx)
    return df.loc[keep]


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
            df["Transfer To"].fillna("").astype(str)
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
            df["Description"].fillna("").astype(str).str.lower()
            + " "
            + df["Category"].fillna("").astype(str).str.lower()
            + " "
            + df["Account"].fillna("").astype(str).str.lower()
            + " "
            + (
                df["Transfer To"].fillna("").astype(str).str.lower()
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
        limit = float(budgets.get(cat, 0.0))
        spent = float(spent_by_cat.get(cat, 0.0))
        if limit <= 0 and spent <= 0:
            continue
        remaining = limit - spent
        pct = (spent / limit * 100.0) if limit > 0 else (100.0 if spent > 0 else 0.0)
        if limit <= 0:
            status = "No Budget"
        elif spent > limit:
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


def load_settings(path: str = SETTINGS_PATH) -> AppSettings:
    """Load persisted settings, falling back to defaults if missing or corrupt."""
    defaults = AppSettings()
    if not os.path.exists(path):
        return defaults
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if not isinstance(raw, dict):
            return defaults
    except Exception:  # noqa: BLE001 - corrupt settings must not block startup
        return defaults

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

    return AppSettings(
        categories=categories,
        accounts=accounts,
        budgets=budgets,
        monthly_budgets=monthly_budgets,
        account_opening_balances=account_opening_balances,
        savings_goal=goal,
    )


def save_settings(settings: AppSettings, path: str = SETTINGS_PATH) -> None:
    """Persist user settings to disk as formatted JSON using an atomic replace."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {
        "categories": settings.categories,
        "accounts": settings.accounts,
        "budgets": settings.budgets,
        "monthly_budgets": settings.monthly_budgets,
        "account_opening_balances": settings.account_opening_balances,
        "savings_goal": settings.savings_goal,
    }
    temp_path = f"{path}.tmp"
    try:
        with open(temp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
