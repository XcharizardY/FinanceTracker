"""AI features module with OpenAI integration and an offline statistical engine."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any

import pandas as pd
from openai import OpenAI

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
CONFIG_PATH = os.path.join(PROJECT_ROOT, "ai_config.json")

DEFAULT_MODEL = "gpt-4o-mini"
FALLBACK_MODELS = ["gpt-4o-mini", "gpt-3.5-turbo"]
REQUEST_TIMEOUT_SEC = 15
MAX_RETRIES = 0

_KEYWORD_MAP: dict[str, list[str]] = {
    "Salary": ["pay", "salary", "payroll", "stipend", "bonus", "wage", "paycheck"],
    "Freelance": ["freelance", "client", "invoice", "contract", "consulting", "gig"],
    "Investment": ["dividend", "interest", "stock", "etf", "crypto", "yield", "bond"],
    "Food": [
        "grocer",
        "lunch",
        "dinner",
        "breakfast",
        "cafe",
        "coffee",
        "restaurant",
        "snack",
        "burger",
        "pizza",
        "subway",
        "bakery",
        "fast food",
        "supermarket",
        "ubereats",
        "doordash",
        "ice cream",
    ],
    "Transport": [
        "gas",
        "fuel",
        "uber",
        "lyft",
        "taxi",
        "bus",
        "metro",
        "subway",
        "parking",
        "flight",
        "train",
        "toll",
        "transit",
    ],
    "Entertainment": [
        "movie",
        "cinema",
        "netflix",
        "spotify",
        "steam",
        "game",
        "dlc",
        "ticket",
        "concert",
        "arcade",
        "bowling",
        "streaming",
        "music",
    ],
    "Bills": [
        "electric",
        "water",
        "internet",
        "wifi",
        "rent",
        "utility",
        "phone",
        "bill",
        "subscription",
        "insurance",
        "mortgage",
    ],
    "Shopping": [
        "amazon",
        "clothes",
        "shoes",
        "shopping",
        "electronics",
        "accessory",
        "store",
        "mall",
        "apparel",
    ],
    "Health": [
        "pharmacy",
        "doctor",
        "clinic",
        "hospital",
        "gym",
        "fitness",
        "dental",
        "medicine",
        "health",
    ],
}


# ------------------------------------------------------------------
# Configuration & API helpers
# ------------------------------------------------------------------


def _load_config() -> dict[str, Any]:
    if not os.path.exists(CONFIG_PATH):
        return {}
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001 - bad config must not block startup
        return {}


def load_ai_config() -> dict[str, str]:
    """Return effective AI configuration values for display in settings UI."""
    cfg = _load_config()
    return {
        "api_key": str(cfg.get("api_key", "")).strip(),
        "model": str(cfg.get("model") or DEFAULT_MODEL).strip(),
        "base_url": str(cfg.get("base_url", "")).strip(),
    }


def save_ai_config(api_key: str, model: str, base_url: str = "") -> None:
    """Persist AI settings to ``ai_config.json`` and clear cached clients."""
    payload: dict[str, str] = {"model": model.strip() or DEFAULT_MODEL}
    if api_key.strip():
        payload["api_key"] = api_key.strip()
    if base_url.strip():
        payload["base_url"] = base_url.strip()

    with open(CONFIG_PATH, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
    _get_client_cached.cache_clear()


def _is_valid_key(api_key: str, base_url: str | None) -> bool:
    key = str(api_key).strip()
    if not key or "REPLACE_ME" in key or "YOUR_" in key or "YOUR-" in key or "..." in key:
        return False
    if base_url:
        return True
    return key.startswith("sk-")


def _get_base_url() -> str | None:
    config = _load_config()
    base_url = os.getenv("OPENAI_BASE_URL") or config.get("base_url")
    if base_url:
        base_url = str(base_url).strip()
    if base_url and not base_url.startswith(("http://", "https://")):
        return None
    return base_url or None


def _get_api_key() -> str | None:
    config = _load_config()
    base_url = _get_base_url()
    env_key = os.getenv("OPENAI_API_KEY")
    cfg_key = config.get("api_key")

    if env_key and _is_valid_key(env_key, base_url):
        return str(env_key).strip()
    if cfg_key and _is_valid_key(cfg_key, base_url):
        return str(cfg_key).strip()
    return None


def _get_model() -> str:
    config = _load_config()
    return str(os.getenv("OPENAI_MODEL") or config.get("model") or DEFAULT_MODEL).strip()


def get_ai_status() -> tuple[bool, str]:
    """Return ``(is_online_configured, status_label)``."""
    api_key = _get_api_key()
    model = _get_model()
    if api_key:
        return True, f"Online ({model})"
    return False, "Offline Analytics Engine"


@lru_cache(maxsize=4)
def _get_client_cached(api_key: str, base_url: str | None) -> OpenAI:
    kwargs: dict[str, Any] = {
        "api_key": api_key,
        "timeout": REQUEST_TIMEOUT_SEC,
        "max_retries": MAX_RETRIES,
    }
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def _extract_text(response: Any) -> str:
    if hasattr(response, "choices"):
        try:
            content = response.choices[0].message.content
            return str(content or "")
        except Exception:  # noqa: BLE001, S110 - malformed response is not fatal
            pass
    return ""


def _call_chat_completion(
    messages: list[dict[str, str]],
) -> tuple[str | None, str | None]:
    """Call OpenAI chat completions with model fallback.

    Returns ``(text_or_none, warning_note_or_none)``.
    """
    api_key = _get_api_key()
    if not api_key:
        return None, None

    client = _get_client_cached(api_key, _get_base_url())
    primary_model = _get_model()
    candidates = [primary_model] + [m for m in FALLBACK_MODELS if m != primary_model]

    last_error: Exception | None = None
    for idx, model in enumerate(candidates):
        try:
            res = client.chat.completions.create(model=model, messages=messages)
            text = _extract_text(res).strip()
            if text:
                return text, None
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            err_msg = str(exc).lower()
            if "429" in err_msg or "quota" in err_msg or "insufficient_quota" in err_msg:
                return None, "API quota exceeded — switched to offline analytics."
            # Only retry fallback models if the error looks model-specific
            if idx == 0 and ("model" in err_msg or "404" in err_msg):
                continue
            return None, f"API unavailable ({exc}) — using offline analytics."

    if last_error is not None:
        return None, f"API unavailable ({last_error}) — using offline analytics."
    return None, None


def _create_response(prompt: str) -> str | None:
    """Backward-compatible single-prompt wrapper returning text or None."""
    text, _ = _call_chat_completion([{"role": "user", "content": prompt}])
    return text


# ------------------------------------------------------------------
# Prompt summarization helpers
# ------------------------------------------------------------------


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    work = df.copy()
    work["Amount"] = pd.to_numeric(work["Amount"], errors="coerce").fillna(0.0)
    work["Date"] = pd.to_datetime(work["Date"], errors="coerce")
    work = work.dropna(subset=["Date"])
    return work


def _summarize_for_prompt(
    df: pd.DataFrame, budgets: dict[str, float] | None = None
) -> str:
    """Build a compact, token-efficient summary of transactions for LLM prompts."""
    work = _prepare_df(df)
    if work.empty:
        return "No valid transactions."

    income_df = work[work["Type"] == "Income"]
    expense_df = work[work["Type"] == "Expense"]
    total_in = float(income_df["Amount"].sum())
    total_out = float(expense_df["Amount"].sum())
    net = total_in - total_out
    rate = (net / total_in * 100.0) if total_in > 0 else 0.0

    min_date = work["Date"].min().strftime("%Y-%m-%d")
    max_date = work["Date"].max().strftime("%Y-%m-%d")

    lines = [
        f"Period: {min_date} to {max_date} ({len(work)} transactions)",
        f"Totals: Income=${total_in:,.2f}, Expenses=${total_out:,.2f}, Net=${net:,.2f}, SavingsRate={rate:.1f}%",
    ]

    monthly = (
        work.assign(Month=work["Date"].dt.to_period("M").astype(str))
        .groupby(["Month", "Type"])["Amount"]
        .sum()
        .unstack(fill_value=0)
    )
    if not monthly.empty:
        lines.append("Monthly Breakdown:")
        for month, row in monthly.iterrows():
            inc = float(row.get("Income", 0.0))
            exp = float(row.get("Expense", 0.0))
            lines.append(f"  - {month}: Income=${inc:,.2f}, Expense=${exp:,.2f}, Net=${inc - exp:,.2f}")

    if not expense_df.empty:
        cat_exp = expense_df.groupby("Category")["Amount"].agg(["sum", "count"]).sort_values("sum", ascending=False)
        lines.append("Expenses by Category:")
        for cat, row in cat_exp.iterrows():
            lines.append(f"  - {cat}: ${float(row['sum']):,.2f} ({int(row['count'])} tx)")

    if not income_df.empty:
        cat_inc = income_df.groupby("Category")["Amount"].sum().sort_values(ascending=False)
        lines.append("Income by Category:")
        for cat, val in cat_inc.items():
            lines.append(f"  - {cat}: ${float(val):,.2f}")

    acc = work.groupby(["Account", "Type"])["Amount"].sum().unstack(fill_value=0)
    if not acc.empty:
        lines.append("By Account:")
        for account, row in acc.iterrows():
            inc = float(row.get("Income", 0.0))
            exp = float(row.get("Expense", 0.0))
            lines.append(f"  - {account}: Income=${inc:,.2f}, Expense=${exp:,.2f}, Net=${inc - exp:,.2f}")

    if budgets:
        lines.append("Configured Category Budgets:")
        for cat, limit in budgets.items():
            lines.append(f"  - {cat}: ${float(limit):,.2f}")

    recent = work.sort_values("Date", ascending=False).head(25)
    lines.append("Most Recent Transactions (up to 25):")
    for _, row in recent.iterrows():
        lines.append(
            f"  - {row['Date'].strftime('%Y-%m-%d')} | {row['Type']} | "
            f"{row['Category']} | {row['Account']} | ${float(row['Amount']):,.2f} | {row.get('Description', '')}"
        )
    return "\n".join(lines)


def _with_notice(body: str, warning: str | None) -> str:
    if warning:
        return f"Note: {warning}\n\n{body}"
    return body


# ------------------------------------------------------------------
# Public features
# ------------------------------------------------------------------


def suggest_category(description: str, categories: list[str]) -> str | None:
    """Suggest the best matching category for a transaction description."""
    if not description or not categories:
        return None
    categories_clean = [str(c).strip() for c in categories if str(c).strip()]
    if not categories_clean:
        return None

    prompt = (
        f"Choose the single best category from {categories_clean} for description: "
        f"'{description}'. Return ONLY the exact category name."
    )
    online_res, _ = _call_chat_completion([{"role": "user", "content": prompt}])
    if online_res:
        lower_res = online_res.strip().lower()
        for cat in categories_clean:
            if cat.lower() == lower_res or cat.lower() in lower_res:
                return cat

    desc_lower = description.lower()
    cat_by_lower = {c.lower(): c for c in categories_clean}
    for cat_key, keywords in _KEYWORD_MAP.items():
        matched_cat = cat_by_lower.get(cat_key.lower())
        if matched_cat and any(k in desc_lower for k in keywords):
            return matched_cat

    for cat in categories_clean:
        if cat.lower() in desc_lower:
            return cat

    return cat_by_lower.get("other", categories_clean[0])


def analyze_spending(df: pd.DataFrame) -> str:
    """Provide financial insights from transaction data."""
    if df is None or df.empty:
        return "No transaction data available for analysis."

    summary = _summarize_for_prompt(df)
    prompt = (
        "You are a concise personal finance advisor. Analyze the summary below and "
        "provide 4 clear, actionable insights with exact numbers:\n\n"
        f"{summary}"
    )
    online_res, warning = _call_chat_completion([{"role": "user", "content": prompt}])
    if online_res:
        return online_res

    work = _prepare_df(df)
    if work.empty:
        return "No valid transaction records available for analysis."

    expenses = work[work["Type"] == "Expense"]
    income = work[work["Type"] == "Income"]

    total_in = float(income["Amount"].sum())
    total_out = float(expenses["Amount"].sum())
    savings = total_in - total_out
    savings_rate = (savings / total_in * 100.0) if total_in > 0 else 0.0

    lines = ["[Offline Financial Insights]\n"]
    lines.append(
        f"• Net Cash Flow: Income ${total_in:,.2f} vs Expenses ${total_out:,.2f} "
        f"-> Net {'+' if savings >= 0 else '-'}${abs(savings):,.2f} ({savings_rate:.1f}% savings rate)."
    )

    if not expenses.empty:
        by_cat = expenses.groupby("Category")["Amount"].sum().sort_values(ascending=False)
        top_parts = [
            f"{cat} (${amt:,.2f}, {amt / total_out * 100:.0f}%)"
            for cat, amt in by_cat.head(3).items()
        ]
        lines.append(f"• Top Expense Categories: {', '.join(top_parts)}.")

        avg_exp = float(expenses["Amount"].mean())
        biggest = expenses.loc[expenses["Amount"].idxmax()]
        lines.append(
            f"• Typical vs Largest Expense: Average ${avg_exp:,.2f}; "
            f"largest was ${float(biggest['Amount']):,.2f} in {biggest['Category']} "
            f"({biggest.get('Description', '') or 'No description'})."
        )

    months = work["Date"].dt.to_period("M").nunique()
    if months >= 2:
        monthly_exp = (
            expenses.assign(Month=expenses["Date"].dt.to_period("M").astype(str))
            .groupby("Month")["Amount"]
            .sum()
            .sort_index()
        )
        if len(monthly_exp) >= 2:
            prev_m, curr_m = monthly_exp.index[-2], monthly_exp.index[-1]
            prev_v, curr_v = float(monthly_exp.iloc[-2]), float(monthly_exp.iloc[-1])
            diff = curr_v - prev_v
            direction = "up" if diff > 0 else "down"
            lines.append(
                f"• Month-over-Month Spend: {curr_m} (${curr_v:,.2f}) is {direction} "
                f"${abs(diff):,.2f} compared to {prev_m} (${prev_v:,.2f})."
            )

    if savings_rate < 20.0 and total_in > 0:
        lines.append(
            "\nRecommendation: Your savings rate is below 20%. Review your top 2 expense categories to free up monthly cash flow."
        )
    else:
        lines.append(
            "\nRecommendation: Strong cash flow discipline — keep directing surplus into your savings goal."
        )

    clean_lines = [line.strip("\n") for line in lines]
    return _with_notice("\n\n".join(clean_lines), warning)


def budget_advice(df: pd.DataFrame, budgets: dict[str, float]) -> str:
    """Evaluate spending against configured category budgets."""
    if df is None or df.empty:
        return "No transaction data available."

    summary = _summarize_for_prompt(df, budgets=budgets)
    prompt = (
        "Review these category budgets vs actual spending and give concise, practical "
        "adjustments:\n\n"
        f"{summary}"
    )
    online_res, warning = _call_chat_completion([{"role": "user", "content": prompt}])
    if online_res:
        return online_res

    work = _prepare_df(df)
    expenses = work[work["Type"] == "Expense"]
    if expenses.empty:
        return "No expenses recorded to evaluate budgets."

    latest_month = expenses["Date"].dt.to_period("M").max()
    month_expenses = expenses[expenses["Date"].dt.to_period("M") == latest_month]
    spent_by_cat = month_expenses.groupby("Category")["Amount"].sum().to_dict()

    lines = [f"[Offline Budget Evaluation — Latest Month: {latest_month}]\n"]
    over_count = 0
    for cat, raw_limit in (budgets or {}).items():
        limit = float(raw_limit)
        if limit <= 0:
            continue
        spent = float(spent_by_cat.get(cat, 0.0))
        pct = spent / limit * 100.0
        if spent > limit:
            status = f"OVER BUDGET by ${spent - limit:,.2f}"
            over_count += 1
        elif pct >= 85.0:
            status = f"Near limit ({pct:.0f}%)"
        else:
            status = f"On track (${limit - spent:,.2f} left)"
        lines.append(f"• {cat}: ${spent:,.2f} / ${limit:,.2f} — {status}")

    unbudgeted = sorted(set(spent_by_cat.keys()) - set((budgets or {}).keys()))
    if unbudgeted:
        lines.append("\nUnbudgeted categories with spend:")
        for cat in unbudgeted:
            lines.append(f"• {cat}: ${float(spent_by_cat[cat]):,.2f}")

    if over_count:
        lines.append(f"\nTip: {over_count} category(ies) exceeded target in {latest_month}.")
    else:
        lines.append(f"\nTip: All budgeted categories are within target for {latest_month}.")

    return _with_notice("\n".join(lines), warning)


def chat_assistant(
    df: pd.DataFrame,
    question: str,
    history: list[dict[str, str]] | None = None,
) -> str:
    """Answer natural-language questions about the user's transactions."""
    clean_q = (question or "").strip()
    if not clean_q:
        return "Please enter a question about your finances."

    summary = _summarize_for_prompt(df)
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "You are Finance Tracker Pro's assistant. Answer concisely and accurately "
                "using ONLY the financial data provided below.\n\n"
                f"{summary}"
            ),
        }
    ]
    if history:
        for turn in history[-6:]:
            role = turn.get("role")
            content = turn.get("content", "")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": clean_q})

    online_res, warning = _call_chat_completion(messages)
    if online_res:
        return online_res

    work = _prepare_df(df)
    if work.empty:
        return _with_notice("There are no transactions recorded yet.", warning)

    q_lower = clean_q.lower()
    expenses = work[work["Type"] == "Expense"]
    income = work[work["Type"] == "Income"]
    total_in = float(income["Amount"].sum())
    total_out = float(expenses["Amount"].sum())
    net = total_in - total_out

    # Match specific category mentioned in the question
    all_cats = [str(c) for c in work["Category"].dropna().unique()]
    matched_cats = [c for c in all_cats if c.lower() in q_lower]
    if matched_cats:
        parts = []
        for cat in matched_cats:
            sub = work[work["Category"] == cat]
            cat_in = float(sub.loc[sub["Type"] == "Income", "Amount"].sum())
            cat_out = float(sub.loc[sub["Type"] == "Expense", "Amount"].sum())
            parts.append(
                f"{cat}: {len(sub)} transactions — Expenses ${cat_out:,.2f}, Income ${cat_in:,.2f}"
            )
        return _with_notice("\n".join(parts), warning)

    # Match specific account mentioned in the question
    all_accs = [str(a) for a in work["Account"].dropna().unique()]
    matched_accs = [a for a in all_accs if a.lower() in q_lower]
    if matched_accs:
        parts = []
        for acc in matched_accs:
            sub = work[work["Account"] == acc]
            acc_in = float(sub.loc[sub["Type"] == "Income", "Amount"].sum())
            acc_out = float(sub.loc[sub["Type"] == "Expense", "Amount"].sum())
            parts.append(
                f"{acc}: {len(sub)} transactions — Income ${acc_in:,.2f}, Expenses ${acc_out:,.2f}, Net ${acc_in - acc_out:,.2f}"
            )
        return _with_notice("\n".join(parts), warning)

    if any(word in q_lower for word in ("top", "biggest", "largest", "highest", "most")):
        if expenses.empty:
            return _with_notice("No expenses recorded yet.", warning)
        top_cats = expenses.groupby("Category")["Amount"].sum().sort_values(ascending=False).head(3)
        top_tx = expenses.sort_values("Amount", ascending=False).head(3)
        lines = ["Top expense categories:"]
        lines.extend(f"• {cat}: ${float(amt):,.2f}" for cat, amt in top_cats.items())
        lines.append("\nLargest single expenses:")
        for _, row in top_tx.iterrows():
            lines.append(
                f"• {row['Date'].strftime('%Y-%m-%d')} | {row['Category']} | ${float(row['Amount']):,.2f} | {row.get('Description', '')}"
            )
        return _with_notice("\n".join(lines), warning)

    if any(word in q_lower for word in ("month", "monthly", "trend")):
        monthly = (
            work.assign(Month=work["Date"].dt.to_period("M").astype(str))
            .groupby(["Month", "Type"])["Amount"]
            .sum()
            .unstack(fill_value=0)
        )
        lines = ["Monthly summary:"]
        for month, row in monthly.iterrows():
            inc = float(row.get("Income", 0.0))
            exp = float(row.get("Expense", 0.0))
            lines.append(f"• {month}: Income ${inc:,.2f}, Expenses ${exp:,.2f}, Net ${inc - exp:,.2f}")
        return _with_notice("\n".join(lines), warning)

    if any(word in q_lower for word in ("save", "saving", "rate", "net", "balance")):
        rate = (net / total_in * 100.0) if total_in > 0 else 0.0
        return _with_notice(
            f"Net balance across {len(work)} transactions is ${net:,.2f} "
            f"(Income ${total_in:,.2f} minus Expenses ${total_out:,.2f}; savings rate {rate:.1f}%).",
            warning,
        )

    if any(word in q_lower for word in ("spent", "spend", "expense", "cost")):
        avg = float(expenses["Amount"].mean()) if not expenses.empty else 0.0
        return _with_notice(
            f"Total recorded expenses: ${total_out:,.2f} across {len(expenses)} transactions (avg ${avg:,.2f}).",
            warning,
        )

    if any(word in q_lower for word in ("earn", "income", "salary", "made")):
        return _with_notice(
            f"Total recorded income: ${total_in:,.2f} across {len(income)} transactions.",
            warning,
        )

    return _with_notice(
        f"[Offline Assistant] {len(work)} transactions recorded: "
        f"Income ${total_in:,.2f}, Expenses ${total_out:,.2f}, Net ${net:,.2f}. "
        "Try asking about a specific category, account, monthly trend, or top expenses.",
        warning,
    )


def detect_unusual_spending(df: pd.DataFrame) -> str:
    """Detect statistical expense outliers and potential duplicate charges."""
    if df is None or df.empty:
        return "No transactions found."

    work = _prepare_df(df)
    expenses = work[work["Type"] == "Expense"].copy()
    if expenses.empty:
        return "No expense records to analyze."

    stats = expenses.groupby("Category")["Amount"].agg(["count", "mean", "std"]).fillna(0)
    flagged: list[tuple[pd.Series, float]] = []

    for _, row in expenses.iterrows():
        cat = row.get("Category")
        amount = float(row.get("Amount", 0))
        if cat in stats.index and stats.loc[cat, "count"] >= 3:
            mean_val = float(stats.loc[cat, "mean"])
            std_val = float(stats.loc[cat, "std"])
            threshold = mean_val + (2.0 * std_val)
            if std_val > 0 and amount > threshold:
                flagged.append((row, threshold))

    # Detect potential duplicate expense rows (same date, category, account, amount)
    dup_mask = expenses.duplicated(
        subset=["Date", "Category", "Account", "Amount"], keep=False
    )
    duplicates = expenses[dup_mask]

    if not flagged and duplicates.empty:
        return "No unusual transaction outliers or duplicate charges detected."

    lines: list[str] = []
    if flagged:
        lines.append("Statistical Outliers (> mean + 2*std in category):")
        flagged.sort(key=lambda pair: float(pair[0]["Amount"]), reverse=True)
        for row, threshold in flagged[:8]:
            lines.append(
                f"• {row['Date'].strftime('%Y-%m-%d')} | {row['Category']} | "
                f"${float(row['Amount']):,.2f} (threshold ${threshold:,.2f}) | {row.get('Description', '')}"
            )

    if not duplicates.empty:
        lines.append("\nPotential Duplicate Charges (same date, category, account, amount):")
        shown: set[tuple[str, str, str, float]] = set()
        for _, row in duplicates.iterrows():
            key = (
                row["Date"].strftime("%Y-%m-%d"),
                str(row["Category"]),
                str(row["Account"]),
                float(row["Amount"]),
            )
            if key in shown:
                continue
            shown.add(key)
            lines.append(
                f"• {key[0]} | {key[1]} | {key[2]} | ${key[3]:,.2f} | {row.get('Description', '')}"
            )

    return "\n".join(lines)
