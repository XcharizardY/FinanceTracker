"""AI features module with Gemini API integration and an offline statistical engine."""

from __future__ import annotations

import json
import os
import re
import shutil
import urllib.error
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import pandas as pd

from models import (
    AI_CONFIG_PATH,
    LEGACY_AI_CONFIG_PATH,
    TRANSFER_CATEGORY,
    normalize_base_url,
    to_cents,
)
from security import read_protected_bytes, write_protected_bytes

CONFIG_PATH = AI_CONFIG_PATH
_SESSION_CIPHER_KEY: bytes | None = None


def set_session_key(cipher_key: bytes | None) -> None:
    """Set or clear the in-memory key used to read/write encrypted AI config."""
    global _SESSION_CIPHER_KEY
    _SESSION_CIPHER_KEY = cipher_key

DEFAULT_MODEL = "gemini-3.6-flash"
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"]
GEMINI_API_BASE = "https://generativelanguage.googleapis.com"
REQUEST_TIMEOUT_SEC = 45
MAX_RETRIES = 0


@dataclass
class AIConfigLoadResult:
    """Outcome of loading ai_config.json, including corrupt-file details."""

    config: dict[str, Any]
    error: str | None = None
    source_path: str = ""

_KEYWORD_MAP: dict[str, list[str]] = {
    "Salary": ["paycheck", "salary", "payroll", "stipend", "bonus", "wage", "direct deposit"],
    "Freelance": ["freelance", "client", "invoice", "contract", "consulting", "gig"],
    "Investment": ["dividend", "interest", "stock", "etf", "crypto", "yield", "bond", "brokerage"],
    "Food": [
        "uber eats",
        "ubereats",
        "doordash",
        "grubhub",
        "fast food",
        "ice cream",
        "whole foods",
        "trader joe",
        "grocer",
        "supermarket",
        "starbucks",
        "chipotle",
        "mcdonald",
        "subway",
        "lunch",
        "dinner",
        "breakfast",
        "cafe",
        "coffee",
        "restaurant",
        "snack",
        "burger",
        "pizza",
        "bakery",
    ],
    "Transport": [
        "subway pass",
        "subway ticket",
        "subway fare",
        "subway card",
        "parking",
        "flight",
        "airline",
        "transit",
        "metro",
        "train",
        "uber",
        "lyft",
        "taxi",
        "fuel",
        "gas",
        "bus",
        "toll",
    ],
    "Entertainment": [
        "streaming",
        "playstation",
        "nintendo",
        "xbox",
        "movie",
        "cinema",
        "netflix",
        "spotify",
        "hulu",
        "disney",
        "steam",
        "game",
        "dlc",
        "ticket",
        "concert",
        "arcade",
        "bowling",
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
        "verizon",
        "comcast",
        "bill",
        "subscription",
        "insurance",
        "mortgage",
    ],
    "Shopping": [
        "electronics",
        "accessory",
        "amazon",
        "walmart",
        "target",
        "costco",
        "clothes",
        "shoes",
        "shopping",
        "store",
        "mall",
        "apparel",
    ],
    "Health": [
        "pharmacy",
        "walgreens",
        "cvs",
        "doctor",
        "dentist",
        "clinic",
        "hospital",
        "gym",
        "fitness",
        "dental",
        "medicine",
        "health",
    ],
}

_CHAT_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "all",
        "am",
        "and",
        "are",
        "at",
        "average",
        "avg",
        "balance",
        "biggest",
        "by",
        "cost",
        "did",
        "do",
        "earn",
        "earned",
        "expense",
        "expenses",
        "for",
        "from",
        "get",
        "highest",
        "how",
        "i",
        "in",
        "income",
        "is",
        "largest",
        "last",
        "latest",
        "made",
        "many",
        "me",
        "month",
        "monthly",
        "most",
        "much",
        "my",
        "net",
        "of",
        "on",
        "or",
        "rate",
        "salary",
        "save",
        "saving",
        "savings",
        "show",
        "spend",
        "spending",
        "spent",
        "summary",
        "the",
        "this",
        "to",
        "top",
        "total",
        "transaction",
        "transactions",
        "transfer",
        "transfers",
        "trend",
        "was",
        "were",
        "what",
        "when",
        "where",
        "with",
    }
)


# ------------------------------------------------------------------
# Configuration & API helpers
# ------------------------------------------------------------------


def _migrate_legacy_config() -> None:
    """Copy the old project-root AI config once, when it exists."""
    if os.path.exists(CONFIG_PATH) or not os.path.exists(LEGACY_AI_CONFIG_PATH):
        return
    try:
        os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
        shutil.copy2(LEGACY_AI_CONFIG_PATH, CONFIG_PATH)
    except OSError:
        pass


def _read_config(
    path: str, cipher_key: bytes | None = None
) -> tuple[dict[str, Any], str | None]:
    """Read AI config, returning an error string instead of raising."""
    if not os.path.exists(path):
        return {}, None
    effective_key = _SESSION_CIPHER_KEY if cipher_key is None else cipher_key
    try:
        raw_bytes = read_protected_bytes(path, effective_key)
        data = json.loads(raw_bytes.decode("utf-8-sig"))
        if not isinstance(data, dict):
            raise TypeError("AI config must contain a JSON object.")
        return data, None
    except Exception as exc:  # noqa: BLE001 - caller preserves the file
        return {}, f"{type(exc).__name__}: {exc}"


def _load_config() -> dict[str, Any]:
    _migrate_legacy_config()
    data, _ = _read_config(CONFIG_PATH)
    return data


def load_ai_config_with_report(
    cipher_key: bytes | None = None,
) -> AIConfigLoadResult:
    """Load raw AI configuration and report an unreadable file."""
    _migrate_legacy_config()
    data, error = _read_config(CONFIG_PATH, cipher_key=cipher_key)
    return AIConfigLoadResult(data, error, CONFIG_PATH)


def load_ai_config(cipher_key: bytes | None = None) -> dict[str, str]:
    """Return effective AI configuration values for display in settings UI."""
    _migrate_legacy_config()
    cfg, _ = _read_config(CONFIG_PATH, cipher_key=cipher_key)
    return {
        "api_key": str(cfg.get("api_key", "")).strip(),
        "model": str(cfg.get("model") or DEFAULT_MODEL).strip(),
        "base_url": str(cfg.get("base_url", "")).strip(),
    }


def save_ai_config(
    api_key: str,
    model: str,
    base_url: str = "",
    cipher_key: bytes | None = None,
) -> None:
    """Persist AI settings to ``ai_config.json`` and clear cached clients.

    The custom base URL is validated first so an invalid value can never make
    the API key fall back to the default Gemini endpoint by accident.
    """
    payload: dict[str, str] = {"model": model.strip() or DEFAULT_MODEL}
    if api_key.strip():
        payload["api_key"] = api_key.strip()
    normalized_url = normalize_base_url(base_url)
    if normalized_url:
        payload["base_url"] = normalized_url

    effective_key = _SESSION_CIPHER_KEY if cipher_key is None else cipher_key
    write_protected_bytes(
        CONFIG_PATH,
        json.dumps(payload, indent=2).encode("utf-8"),
        effective_key,
    )
    if os.name != "nt":
        try:
            os.chmod(CONFIG_PATH, 0o600)
        except OSError:
            pass
    _get_client_cached.cache_clear()


def _is_valid_key(api_key: str, base_url: str | None) -> bool:
    key = str(api_key).strip()
    if not key or "REPLACE_ME" in key or "YOUR_" in key or "YOUR-" in key or "..." in key:
        return False
    if base_url:
        return True
    if key.startswith("sk-"):
        return False
    return key.startswith("AIza") or len(key) >= 16


def _get_base_url() -> str | None:
    config = _load_config()
    base_url = os.getenv("GEMINI_BASE_URL") or config.get("base_url")
    if not base_url:
        return None
    return normalize_base_url(str(base_url)) or None


def _get_api_key() -> str | None:
    config = _load_config()
    try:
        base_url = _get_base_url()
    except ValueError:
        return None
    env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    cfg_key = config.get("api_key")

    if env_key and _is_valid_key(env_key, base_url):
        return str(env_key).strip()
    if cfg_key and _is_valid_key(cfg_key, base_url):
        return str(cfg_key).strip()
    return None


def _get_model() -> str:
    config = _load_config()
    model = str(os.getenv("GEMINI_MODEL") or config.get("model") or DEFAULT_MODEL).strip()
    if not model:
        return DEFAULT_MODEL
    return model


def get_ai_status() -> tuple[bool, str]:
    """Return ``(is_online_configured, status_label)``."""
    try:
        _get_base_url()
    except ValueError:
        return False, "Offline (invalid base URL)"
    api_key = _get_api_key()
    model = _get_model()
    if api_key:
        return True, f"Online ({model})"
    return False, "Offline Analytics Engine"


@lru_cache(maxsize=4)
def _get_client_cached(api_key: str, base_url: str | None) -> Any:
    from google import genai
    from google.genai import types

    http_options = types.HttpOptions(timeout=REQUEST_TIMEOUT_SEC * 1000)
    if base_url:
        http_options = types.HttpOptions(
            base_url=base_url, timeout=REQUEST_TIMEOUT_SEC * 1000
        )
    return genai.Client(api_key=api_key, http_options=http_options)


def _extract_text(response: Any) -> str:
    if isinstance(response, dict):
        try:
            parts = response["candidates"][0]["content"]["parts"]
            return "".join(str(part.get("text", "")) for part in parts if isinstance(part, dict))
        except Exception:  # noqa: BLE001
            return ""
    text = getattr(response, "text", None)
    if text:
        return str(text)
    if hasattr(response, "candidates"):
        try:
            parts = response.candidates[0].content.parts
            return "".join(str(getattr(part, "text", "") or "") for part in parts)
        except Exception:  # noqa: BLE001 - malformed SDK response
            return ""
    return ""


def _split_messages(
    messages: list[dict[str, str]],
) -> tuple[str, list[tuple[str, str]]]:
    """Convert chat messages into Gemini system instruction and ``(role, text)`` turns."""
    system_parts = [
        str(m.get("content", "")).strip()
        for m in messages
        if m.get("role") == "system" and str(m.get("content", "")).strip()
    ]
    turns: list[tuple[str, str]] = []
    for m in messages:
        role = m.get("role")
        content = str(m.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            turns.append(("model" if role == "assistant" else "user", content))
    return "\n\n".join(system_parts), turns


def _generate_with_sdk(
    client: Any,
    model: str,
    system_instruction: str,
    turns: list[tuple[str, str]],
) -> str:
    from google.genai import types

    contents = [
        types.Content(role=role, parts=[types.Part.from_text(text=text)])
        for role, text in turns
    ]
    config = (
        types.GenerateContentConfig(system_instruction=system_instruction)
        if system_instruction
        else None
    )
    res = client.models.generate_content(model=model, contents=contents, config=config)
    return _extract_text(res).strip()


def _generate_with_rest(
    api_key: str,
    base_url: str | None,
    model: str,
    system_instruction: str,
    turns: list[tuple[str, str]],
) -> str:
    root = (base_url or GEMINI_API_BASE).rstrip("/")
    if root.endswith(("/v1beta", "/v1")):
        url = f"{root}/models/{model}:generateContent"
    else:
        url = f"{root}/v1beta/models/{model}:generateContent"

    payload: dict[str, Any] = {
        "contents": [{"role": role, "parts": [{"text": text}]} for role, text in turns]
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except OSError:
            pass
        raise RuntimeError(f"HTTP {exc.code}: {detail or exc.reason}") from exc
    return _extract_text(data).strip()


def _is_transient_api_error(message: str) -> bool:
    """Return True for retryable Gemini failures (quota, overload, timeout)."""
    if re.search(r"\b(?:429|500|502|503|504)\b", message):
        return True
    return any(
        marker in message
        for marker in (
            "quota",
            "resource_exhausted",
            "timeout",
            "timed out",
            "deadline",
            "unavailable",
            "overloaded",
            "temporarily",
        )
    )


def _call_chat_completion(
    messages: list[dict[str, str]],
) -> tuple[str | None, str | None]:
    """Call Gemini generateContent with model fallback.

    Returns ``(text_or_none, warning_note_or_none)``.
    """
    try:
        base_url = _get_base_url()
    except ValueError as exc:
        return None, f"{exc} — using offline analytics."
    api_key = _get_api_key()
    if not api_key:
        return None, None

    client = None
    try:
        client = _get_client_cached(api_key, base_url)
    except ImportError:
        client = None
    except Exception as exc:  # noqa: BLE001 - offline mode must still work
        return None, f"Online AI unavailable ({exc}) — using offline analytics."

    system_instruction, turns = _split_messages(messages)
    if not turns:
        return None, None

    primary_model = _get_model()
    candidates = [primary_model] + [m for m in FALLBACK_MODELS if m != primary_model]

    last_error: Exception | None = None
    last_was_quota = False
    for idx, model in enumerate(candidates):
        try:
            if client is not None:
                text = _generate_with_sdk(client, model, system_instruction, turns)
            else:
                text = _generate_with_rest(
                    api_key, base_url, model, system_instruction, turns
                )
            if text:
                return text, None
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            err_msg = str(exc).lower()
            is_quota = (
                "429" in err_msg
                or "quota" in err_msg
                or "resource_exhausted" in err_msg
            )
            last_was_quota = is_quota
            if is_quota or _is_transient_api_error(err_msg):
                if idx + 1 < len(candidates):
                    continue
                break
            # Only retry fallback models if the error looks model-specific
            if idx == 0 and ("model" in err_msg or "404" in err_msg or "not_found" in err_msg):
                last_was_quota = False
                continue
            return None, f"API unavailable ({exc}) — using offline analytics."

    if last_was_quota:
        return None, "API quota exceeded — switched to offline analytics."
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


def _keyword_matches(keyword: str, text: str) -> bool:
    """Match a keyword at a word start so short tokens do not false-positive inside words."""
    return bool(re.search(rf"\b{re.escape(keyword)}", text))


def suggest_category(description: str, categories: list[str]) -> str | None:
    """Suggest the best matching category for a transaction description."""
    if not description or not categories:
        return None
    categories_clean = [
        str(c).strip()
        for c in categories
        if str(c).strip() and str(c).strip() != TRANSFER_CATEGORY
    ]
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
    best_cat: str | None = None
    best_len = 0
    for cat_key, keywords in _KEYWORD_MAP.items():
        matched_cat = cat_by_lower.get(cat_key.lower())
        if not matched_cat:
            continue
        for keyword in keywords:
            if _keyword_matches(keyword, desc_lower) and len(keyword) > best_len:
                best_cat = matched_cat
                best_len = len(keyword)
    if best_cat is not None:
        return best_cat

    for cat in categories_clean:
        if _keyword_matches(cat.lower(), desc_lower):
            return cat

    return cat_by_lower.get("other", categories_clean[0])


def _spending_facts(df: pd.DataFrame) -> list[str]:
    """Build deterministic facts used to anchor AI insights."""
    work = _prepare_df(df)
    if work.empty:
        return []

    income = work[work["Type"] == "Income"]
    expenses = work[work["Type"] == "Expense"]
    total_in = float(income["Amount"].sum())
    total_out = float(expenses["Amount"].sum())
    net = total_in - total_out
    rate = (net / total_in * 100.0) if total_in > 0 else 0.0

    facts = [
        (
            f"Period: {work['Date'].min():%Y-%m-%d} to "
            f"{work['Date'].max():%Y-%m-%d} ({len(work)} transactions)."
        ),
        (
            f"Income ${total_in:,.2f}; Expenses ${total_out:,.2f}; "
            f"Net Cash Flow {'+' if net >= 0 else '-'}${abs(net):,.2f}; "
            f"Savings rate {rate:.1f}%."
        ),
    ]

    if not expenses.empty:
        by_cat = (
            expenses.groupby("Category")["Amount"]
            .agg(["sum", "count"])
            .sort_values("sum", ascending=False)
        )
        top_parts = [
            (
                f"{cat} (${float(row['sum']):,.2f}, "
                f"{float(row['sum']) / total_out * 100:.0f}%, "
                f"{int(row['count'])} tx)"
            )
            for cat, row in by_cat.head(3).iterrows()
        ]
        facts.append(f"Top expense categories by amount: {', '.join(top_parts)}.")

        by_frequency = by_cat.sort_values(["count", "sum"], ascending=False)
        frequent_cat = str(by_frequency.index[0])
        frequent_row = by_frequency.iloc[0]
        facts.append(
            f"Most frequent expense category: {frequent_cat} "
            f"({int(frequent_row['count'])} transactions, "
            f"${float(frequent_row['sum']):,.2f})."
        )

        avg_exp = float(expenses["Amount"].mean())
        biggest = expenses.iloc[int(expenses["Amount"].to_numpy().argmax())]
        facts.append(
            f"Average expense ${avg_exp:,.2f}; largest single expense "
            f"${float(biggest['Amount']):,.2f} in {biggest['Category']} "
            f"({biggest.get('Description', '') or 'no description'})."
        )
    else:
        facts.append("No expenses recorded.")

    if not income.empty:
        income_parts = [
            f"{cat} (${float(val):,.2f})"
            for cat, val in income.groupby("Category")["Amount"]
            .sum()
            .sort_values(ascending=False)
            .items()
        ]
        facts.append(f"Income by category: {', '.join(income_parts)}.")
    else:
        facts.append("No income recorded.")

    if not expenses.empty:
        monthly = (
            expenses.assign(Month=expenses["Date"].dt.to_period("M").astype(str))
            .groupby("Month")["Amount"]
            .sum()
            .sort_index()
        )
        if len(monthly) >= 2:
            prev_m, curr_m = monthly.index[-2], monthly.index[-1]
            prev_v, curr_v = float(monthly.iloc[-2]), float(monthly.iloc[-1])
            diff = curr_v - prev_v
            direction = "up" if diff > 0 else "down"
            facts.append(
                f"Latest month spend: {curr_m} ${curr_v:,.2f}, {direction} "
                f"${abs(diff):,.2f} vs {prev_m} ${prev_v:,.2f}."
            )

    account_net = (
        work.assign(
            Signed=work["Amount"].where(work["Type"] == "Income", -work["Amount"])
        )
        .groupby("Account")["Signed"]
        .sum()
        .sort_values(ascending=False)
    )
    if not account_net.empty:
        account_parts = [
            f"{account} {'+' if float(value) >= 0 else '-'}"
            f"${abs(float(value)):,.2f}"
            for account, value in account_net.items()
        ]
        facts.append(f"Account net cash flow: {', '.join(account_parts)}.")

    return facts


def _spending_recommendation(df: pd.DataFrame) -> str:
    """Return the deterministic recommendation used when AI is unavailable."""
    work = _prepare_df(df)
    if work.empty:
        return "No valid transaction records available for analysis."
    income = float(work.loc[work["Type"] == "Income", "Amount"].sum())
    expenses = float(work.loc[work["Type"] == "Expense", "Amount"].sum())
    savings_rate = ((income - expenses) / income * 100.0) if income > 0 else 0.0
    if savings_rate < 20.0 and income > 0:
        return (
            "Recommendation: Your savings rate is below 20%. Review your top 2 "
            "expense categories to free up monthly cash flow."
        )
    return (
        "Recommendation: Strong cash flow discipline — keep directing surplus "
        "into your savings goal."
    )


def analyze_spending(df: pd.DataFrame) -> str:
    """Provide financial insights from transaction data."""
    if df is None or df.empty:
        return "No transaction data available for analysis."

    facts = _spending_facts(df)
    if not facts:
        return "No valid transaction records available for analysis."
    snapshot = "Verified snapshot:\n" + "\n".join(
        f"• {fact}" for fact in facts
    )
    # The app tracks transaction flow, not account balances. Keep account
    # flow in the user-visible snapshot but out of the advice prompt so the
    # model cannot turn it into debt or payoff advice.
    prompt_facts = [
        fact for fact in facts if not fact.startswith("Account net cash flow:")
    ]

    prompt = (
        "You are a concise personal finance advisor. Write 3-4 specific, "
        "actionable recommendations using ONLY the verified facts below.\n"
        "Rules:\n"
        "- Do not invent or recalculate numbers.\n"
        "- Do not call a category 'largest' or 'highest' unless it is first in "
        "'Top expense categories by amount'.\n"
        "- Refer to transaction counts as 'most frequent', not 'largest'.\n"
        "- The app tracks transactions, not account balances; do not give "
        "advice about paying off, owing, or clearing account balances.\n"
        "- Each recommendation must name a concrete action and a target, "
        "amount, or next step; avoid generic advice like 'monitor' or 'keep "
        "track'.\n"
        "- Use the facts to justify the action, but do not repeat the full "
        "snapshot.\n\n"
        "VERIFIED FACTS:\n"
        + "\n".join(f"- {fact}" for fact in prompt_facts)
    )
    online_res, warning = _call_chat_completion([{"role": "user", "content": prompt}])
    if online_res:
        return f"{snapshot}\n\nAI recommendations:\n{online_res}"

    recommendation = _spending_recommendation(df)
    return _with_notice(f"{snapshot}\n\n{recommendation}", warning)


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
        limit_cents = to_cents(raw_limit)
        if limit_cents <= 0:
            continue
        spent_cents = to_cents(spent_by_cat.get(cat, 0.0))
        limit = limit_cents / 100.0
        spent = spent_cents / 100.0
        pct = spent_cents / limit_cents * 100.0
        if spent_cents > limit_cents:
            status = f"OVER BUDGET by ${(spent_cents - limit_cents) / 100.0:,.2f}"
            over_count += 1
        elif pct >= 85.0:
            status = f"Near limit ({pct:.0f}%)"
        else:
            status = f"On track (${(limit_cents - spent_cents) / 100.0:,.2f} left)"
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


def _resolve_chat_scope(
    work: pd.DataFrame, q_lower: str
) -> tuple[pd.DataFrame, str | None, str | None]:
    """Scope offline chat queries when the user asks about a specific month."""
    months = sorted(work["Date"].dt.to_period("M").astype(str).unique().tolist())
    if not months:
        return work, None, None

    explicit = re.search(r"\b(20\d{2}-(?:0[1-9]|1[0-2]))\b", q_lower)
    if explicit:
        month = explicit.group(1)
        scoped = work[work["Date"].dt.to_period("M").astype(str) == month]
        return scoped, month, (f"No transactions found for {month}." if scoped.empty else None)

    if any(phrase in q_lower for phrase in ("this month", "current month", "latest month")):
        month = months[-1]
        return work[work["Date"].dt.to_period("M").astype(str) == month], month, None

    if "last month" in q_lower or "previous month" in q_lower:
        month = months[-2] if len(months) >= 2 else months[-1]
        return work[work["Date"].dt.to_period("M").astype(str) == month], month, None

    return work, None, None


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
                "You are Finance Tracker's assistant. Answer concisely and accurately "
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
    scoped, scope_label, empty_scope_msg = _resolve_chat_scope(work, q_lower)
    if empty_scope_msg:
        return _with_notice(empty_scope_msg, warning)
    scope_prefix = f"[{scope_label}] " if scope_label else ""

    expenses = scoped[scoped["Type"] == "Expense"]
    income = scoped[scoped["Type"] == "Income"]
    total_in = float(income["Amount"].sum())
    total_out = float(expenses["Amount"].sum())
    net = total_in - total_out

    # Match specific category mentioned in the question
    all_cats = [str(c) for c in scoped["Category"].dropna().unique() if str(c) != TRANSFER_CATEGORY]
    matched_cats = [c for c in all_cats if c.lower() in q_lower]
    if matched_cats:
        parts = []
        for cat in matched_cats:
            sub = scoped[scoped["Category"] == cat]
            cat_in = float(sub.loc[sub["Type"] == "Income", "Amount"].sum())
            cat_out = float(sub.loc[sub["Type"] == "Expense", "Amount"].sum())
            parts.append(
                f"{scope_prefix}{cat}: {len(sub)} transactions — Expenses ${cat_out:,.2f}, Income ${cat_in:,.2f}"
            )
        return _with_notice("\n".join(parts), warning)

    # Match specific account mentioned in the question
    all_accs = {str(a) for a in scoped["Account"].dropna().unique() if str(a).strip()}
    if "Transfer To" in scoped.columns:
        all_accs.update(
            str(a)
            for a in scoped.loc[scoped["Type"] == TRANSFER_CATEGORY, "Transfer To"].dropna().unique()
            if str(a).strip()
        )
    matched_accs = [a for a in sorted(all_accs) if a.lower() in q_lower]
    if matched_accs:
        parts = []
        for acc in matched_accs:
            sub = scoped[scoped["Account"] == acc]
            acc_in = float(sub.loc[sub["Type"] == "Income", "Amount"].sum())
            acc_out = float(sub.loc[sub["Type"] == "Expense", "Amount"].sum())
            t_out = float(sub.loc[sub["Type"] == TRANSFER_CATEGORY, "Amount"].sum())
            t_in = 0.0
            if "Transfer To" in scoped.columns:
                t_in = float(
                    scoped.loc[
                        (scoped["Type"] == TRANSFER_CATEGORY) & (scoped["Transfer To"] == acc),
                        "Amount",
                    ].sum()
                )
            tx_count = int(
                (scoped["Account"] == acc).sum()
                + (
                    ((scoped["Type"] == TRANSFER_CATEGORY) & (scoped["Transfer To"] == acc)).sum()
                    if "Transfer To" in scoped.columns
                    else 0
                )
            )
            transfer_note = (
                f", Transfers +${t_in:,.2f} / -${t_out:,.2f}"
                if (t_in > 0 or t_out > 0)
                else ""
            )
            parts.append(
                f"{scope_prefix}{acc}: {tx_count} transactions — Income ${acc_in:,.2f}, "
                f"Expenses ${acc_out:,.2f}, Net ${acc_in - acc_out:,.2f}{transfer_note}"
            )
        return _with_notice("\n".join(parts), warning)

    if "transfer" in q_lower:
        transfers = scoped[scoped["Type"] == TRANSFER_CATEGORY]
        if transfers.empty:
            return _with_notice(f"{scope_prefix}No transfers recorded.", warning)
        total_moved = float(transfers["Amount"].sum())
        lines = [
            f"{scope_prefix}Transfers: {len(transfers)} transaction(s), total moved ${total_moved:,.2f}."
        ]
        for _, row in transfers.sort_values("Date", ascending=False).head(5).iterrows():
            dest = row.get("Transfer To", "") or "?"
            lines.append(
                f"• {row['Date'].strftime('%Y-%m-%d')} | {row['Account']} → {dest} | ${float(row['Amount']):,.2f}"
            )
        return _with_notice("\n".join(lines), warning)

    if any(word in q_lower for word in ("top", "biggest", "largest", "highest", "most")):
        if expenses.empty:
            return _with_notice(f"{scope_prefix}No expenses recorded yet.", warning)
        top_cats = expenses.groupby("Category")["Amount"].sum().sort_values(ascending=False).head(3)
        top_tx = expenses.sort_values("Amount", ascending=False).head(3)
        lines = [f"{scope_prefix}Top expense categories:"]
        lines.extend(f"• {cat}: ${float(amt):,.2f}" for cat, amt in top_cats.items())
        lines.append("\nLargest single expenses:")
        for _, row in top_tx.iterrows():
            lines.append(
                f"• {row['Date'].strftime('%Y-%m-%d')} | {row['Category']} | ${float(row['Amount']):,.2f} | {row.get('Description', '')}"
            )
        return _with_notice("\n".join(lines), warning)

    if any(word in q_lower for word in ("month", "monthly", "trend")) and not scope_label:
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

    # Search descriptions for specific merchants/keywords when no category or account matched
    query_tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]{2,}", q_lower)
        if tok not in _CHAT_STOPWORDS and not re.fullmatch(r"20\d{2}|0?\d|1[0-2]", tok)
    ]
    if query_tokens and "Description" in scoped.columns:
        desc_series = scoped["Description"].fillna("").astype(str).str.lower()
        for tok in sorted(query_tokens, key=len, reverse=True):
            matches = scoped[desc_series.str.contains(tok, regex=False)]
            if not matches.empty:
                m_in = float(matches.loc[matches["Type"] == "Income", "Amount"].sum())
                m_out = float(matches.loc[matches["Type"] == "Expense", "Amount"].sum())
                lines = [
                    (
                        f"{scope_prefix}Matching '{tok}': {len(matches)} transaction(s) — "
                        f"Expenses ${m_out:,.2f}, Income ${m_in:,.2f}"
                    )
                ]
                for _, row in matches.sort_values("Date", ascending=False).head(5).iterrows():
                    lines.append(
                        f"• {row['Date'].strftime('%Y-%m-%d')} | {row['Category']} | "
                        f"${float(row['Amount']):,.2f} | {row.get('Description', '')}"
                    )
                return _with_notice("\n".join(lines), warning)

    if any(word in q_lower for word in ("save", "saving", "rate", "net", "balance")):
        rate = (net / total_in * 100.0) if total_in > 0 else 0.0
        return _with_notice(
            f"{scope_prefix}Net balance across {len(scoped)} transactions is ${net:,.2f} "
            f"(Income ${total_in:,.2f} minus Expenses ${total_out:,.2f}; savings rate {rate:.1f}%).",
            warning,
        )

    if any(word in q_lower for word in ("spent", "spend", "expense", "cost")):
        avg = float(expenses["Amount"].mean()) if not expenses.empty else 0.0
        return _with_notice(
            f"{scope_prefix}Total recorded expenses: ${total_out:,.2f} across {len(expenses)} transactions (avg ${avg:,.2f}).",
            warning,
        )

    if any(word in q_lower for word in ("earn", "income", "salary", "made")):
        return _with_notice(
            f"{scope_prefix}Total recorded income: ${total_in:,.2f} across {len(income)} transactions.",
            warning,
        )

    return _with_notice(
        f"[Offline Assistant] {scope_prefix}{len(scoped)} transactions recorded: "
        f"Income ${total_in:,.2f}, Expenses ${total_out:,.2f}, Net ${net:,.2f}. "
        "Try asking about a specific category, account, merchant, month (YYYY-MM), transfers, or top expenses.",
        warning,
    )


def detect_unusual_spending(df: pd.DataFrame) -> str:
    """Detect robust expense outliers and potential duplicate charges."""
    if df is None or df.empty:
        return "No transactions found."

    work = _prepare_df(df)
    expenses = work[work["Type"] == "Expense"].copy()
    if expenses.empty:
        return "No expense records to analyze."

    stats: dict[str, tuple[int, float, float]] = {}
    for category, amounts in expenses.groupby("Category")["Amount"]:
        values = amounts.astype(float)
        median = float(values.median())
        mad = float((values - median).abs().median())
        stats[str(category)] = (len(values), median, mad)

    flagged: list[tuple[pd.Series, float]] = []
    for _, row in expenses.iterrows():
        cat = str(row.get("Category"))
        amount = float(row.get("Amount", 0))
        count, median, mad = stats.get(cat, (0, 0.0, 0.0))
        if count < 3:
            continue
        if mad > 0:
            # Modified z-score: 0.6745 * (x - median) / MAD. The threshold is
            # robust to a single large value, so it works with only 3-4 rows.
            score = 0.6745 * (amount - median) / mad
            threshold = median + (3.5 / 0.6745) * mad
            if score > 3.5:
                flagged.append((row, threshold))
        else:
            # With a zero MAD every normal value is identical. Fall back to a
            # simple "3x median, at least $25 above it" rule.
            threshold = max(3.0 * median, median + 25.0)
            if amount > threshold:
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
        lines.append("Unusual Charges (robust outliers in category):")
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
