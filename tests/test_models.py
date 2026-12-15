"""Unit tests for data normalization, filtering, analytics, and settings persistence."""

from __future__ import annotations

import os
import sys

import pandas as pd
import pytest

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import models
from models import (
    AppSettings,
    available_months,
    budget_limits_for_month,
    compute_account_balances,
    compute_budget_progress,
    compute_totals,
    create_backup_from_dataframe,
    create_daily_backup,
    empty_dataframe,
    filter_transactions,
    format_compact_currency,
    format_currency,
    format_currency_short,
    list_backups,
    load_settings,
    merge_transactions,
    migrate_legacy_autosave,
    normalize_dataframe,
    normalize_dataframe_with_report,
    parse_amount,
    prune_backups,
    read_csv_robust,
    referenced_accounts,
    rename_account_references,
    rename_category_references,
    save_settings,
)


def test_normalize_dataframe_validates_and_cleans_rows() -> None:
    raw = pd.DataFrame(
        [
            {"date": "2026-01-01", "type": "income", "amount": "3000", "category": "Salary", "account": "Bank", "description": "Pay"},
            {"date": "2026-01-02", "type": "Expense", "amount": 25.5, "category": "", "account": "", "description": None},
            {"date": "bad-date", "type": "Expense", "amount": 10},
            {"date": "2026-01-03", "type": "Expense", "amount": -5},
            {"date": "2026-01-04", "type": "Transfer", "amount": 100},
        ]
    )
    norm, dropped = normalize_dataframe(raw, default_account="Cash")
    assert dropped == 3
    assert len(norm) == 2
    assert norm.loc[0, "Type"] == "Income"
    assert norm.loc[1, "Category"] == "Other"
    assert norm.loc[1, "Account"] == "Cash"
    assert norm.loc[1, "Description"] == ""


def test_normalize_dataframe_raises_when_required_columns_missing() -> None:
    raw = pd.DataFrame([{"Date": "2026-01-01", "Amount": 10}])
    with pytest.raises(ValueError, match="Type"):
        normalize_dataframe(raw)


def test_normalize_dataframe_accepts_common_column_aliases() -> None:
    raw = pd.DataFrame(
        [
            {
                "Transaction Date": "2026-01-01",
                "Transaction Type": "Expense",
                "Category Name": "Food",
                "Account Name": "Bank",
                "Transaction Amount": "12.50",
                "Memo": "Lunch",
            },
            {
                "Transaction Date": "2026-01-02",
                "Transaction Type": "Transfer",
                "Account Name": "Bank",
                "To Account": "Savings",
                "Transaction Amount": 100,
                "Notes": "Move to savings",
            },
        ]
    )

    norm, dropped = normalize_dataframe(raw, default_account="Cash")

    assert dropped == 0
    assert norm.loc[0, "Date"] == pd.Timestamp("2026-01-01")
    assert norm.loc[0, "Category"] == "Food"
    assert norm.loc[0, "Account"] == "Bank"
    assert norm.loc[0, "Amount"] == 12.5
    assert norm.loc[0, "Description"] == "Lunch"
    assert norm.loc[1, "Transfer To"] == "Savings"
    assert norm.loc[1, "Category"] == "Transfer"


def test_merge_transactions_deduplicates_exact_rows() -> None:
    df1, _ = normalize_dataframe(
        pd.DataFrame(
            [
                {"Date": "2026-01-01", "Type": "Expense", "Category": "Food", "Account": "Cash", "Amount": 12.0, "Description": "Lunch"},
            ]
        )
    )
    df2, _ = normalize_dataframe(
        pd.DataFrame(
            [
                {"Date": "2026-01-01", "Type": "Expense", "Category": "Food", "Account": "Cash", "Amount": 12.0, "Description": "Lunch"},
                {"Date": "2026-01-02", "Type": "Expense", "Category": "Food", "Account": "Cash", "Amount": 15.0, "Description": "Dinner"},
            ]
        )
    )
    merged, added, skipped = merge_transactions(df1, df2, deduplicate=True)
    assert added == 1
    assert skipped == 1
    assert len(merged) == 2


def test_merge_transactions_preserves_genuine_repeated_purchases() -> None:
    repeated = pd.DataFrame(
        [
            {"Date": "2026-01-01", "Type": "Expense", "Category": "Transport", "Account": "Cash", "Amount": 2.75, "Description": "Bus fare"},
            {"Date": "2026-01-01", "Type": "Expense", "Category": "Transport", "Account": "Cash", "Amount": 2.75, "Description": "Bus fare"},
        ]
    )
    incoming, _ = normalize_dataframe(repeated)

    empty_merged, added, skipped = merge_transactions(
        empty_dataframe(), incoming, deduplicate=True
    )
    assert added == 2
    assert skipped == 0
    assert len(empty_merged) == 2

    existing = incoming.iloc[:1].reset_index(drop=True)
    three_incoming = pd.concat([incoming, incoming.iloc[:1]], ignore_index=True)
    merged, added, skipped = merge_transactions(
        existing, three_incoming, deduplicate=True
    )
    assert added == 2
    assert skipped == 1
    assert len(merged) == 3


def test_filter_transactions_preserves_original_indices() -> None:
    df, _ = normalize_dataframe(
        pd.DataFrame(
            [
                {"Date": "2026-01-01", "Type": "Income", "Category": "Salary", "Account": "Bank", "Amount": 3000, "Description": "Jan Salary"},
                {"Date": "2026-01-05", "Type": "Expense", "Category": "Food", "Account": "Cash", "Amount": 20, "Description": "Coffee Shop"},
                {"Date": "2026-02-01", "Type": "Expense", "Category": "Bills", "Account": "Bank", "Amount": 100, "Description": "Internet"},
            ]
        )
    )
    filtered = filter_transactions(
        df,
        search="coffee",
        tx_type="Expense",
        category="Food",
        account="Cash",
        date_from=pd.Timestamp("2026-01-01"),
        date_to=pd.Timestamp("2026-01-31"),
    )
    assert list(filtered.index) == [1]


def test_filter_transactions_includes_the_whole_end_date() -> None:
    df, _ = normalize_dataframe(
        pd.DataFrame(
            [
                {"Date": "2026-01-31", "Type": "Expense", "Amount": 10},
                {"Date": "2026-02-01", "Type": "Expense", "Amount": 20},
            ]
        )
    )
    filtered = filter_transactions(
        df,
        date_from=pd.Timestamp("2026-01-01"),
        date_to=pd.Timestamp("2026-01-31"),
    )
    assert len(filtered) == 1
    assert filtered.iloc[0]["Amount"] == 10.0


def test_compute_totals_and_format_currency() -> None:
    df, _ = normalize_dataframe(
        pd.DataFrame(
            [
                {"Date": "2026-01-01", "Type": "Income", "Amount": 1000},
                {"Date": "2026-01-02", "Type": "Expense", "Amount": 250},
            ]
        )
    )
    inc, exp, sav, rate = compute_totals(df)
    assert inc == 1000.0
    assert exp == 250.0
    assert sav == 750.0
    assert rate == pytest.approx(75.0)
    assert format_currency(-42.5) == "-$42.50"


def test_currency_formatters_for_dense_tables() -> None:
    assert format_currency_short(4400) == "$4,400"
    assert format_currency_short(64.3) == "$64.30"
    assert format_currency_short(-1250) == "-$1,250"

    assert format_compact_currency(950) == "$950"
    assert format_compact_currency(1250) == "$1.2k"
    assert format_compact_currency(-2_400_000) == "-$2.4M"
    assert format_compact_currency(float("nan")) == "$0"


def test_budget_progress_rounds_to_cents() -> None:
    df, _ = normalize_dataframe(
        pd.DataFrame(
            [
                {"Date": "2026-01-01", "Type": "Expense", "Category": "Food", "Amount": 0.1},
                {"Date": "2026-01-02", "Type": "Expense", "Category": "Food", "Amount": 0.2},
            ]
        )
    )
    exact = compute_budget_progress(df, {"Food": 0.3})[0]
    assert exact["spent"] == 0.3
    assert exact["remaining"] == 0.0
    assert exact["status"] == "Near Limit"

    over, _ = normalize_dataframe(
        pd.DataFrame(
            [
                {"Date": "2026-01-01", "Type": "Expense", "Category": "Food", "Amount": 0.31},
            ]
        )
    )
    cents_over = compute_budget_progress(over, {"Food": 0.3})[0]
    assert cents_over["remaining"] == -0.01
    assert cents_over["status"] == "Over Budget"


def test_compute_budget_progress_and_account_balances() -> None:
    df, _ = normalize_dataframe(
        pd.DataFrame(
            [
                {"Date": "2026-01-01", "Type": "Income", "Category": "Salary", "Account": "Bank", "Amount": 2000},
                {"Date": "2026-01-03", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 600},
                {"Date": "2026-02-03", "Type": "Expense", "Category": "Food", "Account": "Card", "Amount": 200},
            ]
        )
    )
    assert available_months(df) == ["2026-02", "2026-01"]

    jan_budgets = compute_budget_progress(df, {"Food": 500.0}, month="2026-01")
    assert jan_budgets[0]["status"] == "Over Budget"
    assert jan_budgets[0]["remaining"] == -100.0

    accounts = {item["account"]: item for item in compute_account_balances(df)}
    assert accounts["Bank"]["net"] == 2000.0
    assert accounts["Card"]["net"] == -800.0


def test_budget_limits_for_month_uses_custom_snapshot() -> None:
    settings = AppSettings(
        budgets={"Food": 500.0, "Bills": 1000.0},
        monthly_budgets={"2026-01": {"Food": 650.0}},
    )

    january = budget_limits_for_month(settings, "2026-01")
    assert january == {"Food": 650.0}
    january["Food"] = 1.0
    assert settings.monthly_budgets["2026-01"]["Food"] == 650.0

    assert budget_limits_for_month(settings, "2026-02") == {
        "Food": 500.0,
        "Bills": 1000.0,
    }
    assert budget_limits_for_month(settings, "All Time") == {
        "Food": 500.0,
        "Bills": 1000.0,
    }


def test_settings_round_trip(tmp_path) -> None:
    settings_file = tmp_path / "settings.json"
    cfg = AppSettings(
        categories=["Salary", "Food"],
        accounts=["Cash", "Bank"],
        budgets={"Food": 450.0},
        monthly_budgets={"2026-01": {"Food": 450.0, "Bills": 900.0}},
        savings_goal=12000.0,
        check_updates=False,
        app_lock_upgrade_prompted=True,
    )
    save_settings(cfg, path=str(settings_file))
    loaded = load_settings(path=str(settings_file))
    assert loaded.categories == ["Salary", "Food"]
    assert loaded.accounts == ["Cash", "Bank"]
    assert loaded.budgets == {"Food": 450.0}
    assert loaded.monthly_budgets == {
        "2026-01": {"Food": 450.0, "Bills": 900.0}
    }
    assert loaded.savings_goal == 12000.0
    assert loaded.check_updates is False
    assert loaded.app_lock_upgrade_prompted is True


def test_load_settings_keeps_legacy_budgets_as_defaults(tmp_path) -> None:
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"budgets": {"Food": 450.0}}', encoding="utf-8")
    loaded = load_settings(path=str(settings_file))
    assert loaded.budgets == {"Food": 450.0}
    assert loaded.monthly_budgets == {}


def test_load_settings_with_report_flags_unreadable_json(tmp_path) -> None:
    settings_file = tmp_path / "settings.json"
    settings_file.write_text('{"categories": ["Food",', encoding="utf-8")

    result = models.load_settings_with_report(path=str(settings_file))

    assert result.error
    assert "JSONDecodeError" in result.error
    assert result.settings.savings_goal == AppSettings().savings_goal
    assert result.source_path == str(settings_file)


def test_load_settings_accepts_utf8_bom(tmp_path) -> None:
    settings_file = tmp_path / "settings.json"
    settings_file.write_bytes(
        b'\xef\xbb\xbf{"savings_goal": 2222.0, "check_updates": false}'
    )

    result = models.load_settings_with_report(path=str(settings_file))

    assert result.error is None
    assert result.settings.savings_goal == 2222.0
    assert result.settings.check_updates is False


@pytest.mark.parametrize("payload", ["[]", "null", '"text"', "42"])
def test_load_settings_with_report_flags_non_object_json(tmp_path, payload) -> None:
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(payload, encoding="utf-8")

    result = models.load_settings_with_report(path=str(settings_file))

    assert result.error
    assert "TypeError" in result.error
    assert result.settings == AppSettings()


def test_load_settings_sanitizes_malformed_values(tmp_path) -> None:
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(
        """
        {
          "categories": [" Food ", "", "Food", 42],
          "accounts": "not-a-list",
          "budgets": {"Food": "abc", "Bills": 120, "Broken": -5},
          "monthly_budgets": {
            "2026-01": {"Food": "abc", "Bills": 250, "Broken": -5},
            "bad": {"Food": 1},
            "2026-13": {"Food": 1},
            "2026-02": "not-a-map"
          },
          "savings_goal": "not-a-number",
          "check_updates": "yes"
        }
        """,
        encoding="utf-8",
    )
    loaded = load_settings(path=str(settings_file))
    assert loaded.categories == ["Food", "42"]
    assert loaded.accounts == ["Cash", "Bank", "Card"]
    assert loaded.budgets == {"Bills": 120.0}
    assert loaded.monthly_budgets == {"2026-01": {"Bills": 250.0}}
    assert loaded.savings_goal == 5000.0
    assert loaded.check_updates is True
    assert loaded.window_width == 1340
    assert loaded.window_height == 840
    assert loaded.window_maximized is False


def test_settings_default_path_is_resolved_at_call_time(tmp_path, monkeypatch) -> None:
    settings_file = tmp_path / "settings.json"
    monkeypatch.setattr(models, "SETTINGS_PATH", str(settings_file))
    monkeypatch.setattr(
        models, "LEGACY_SETTINGS_PATH", str(tmp_path / "legacy-settings.json")
    )

    save_settings(AppSettings(savings_goal=4321.0))

    assert settings_file.exists()
    assert load_settings().savings_goal == 4321.0


def test_settings_round_trip_preserves_window_state(tmp_path) -> None:
    settings_file = tmp_path / "settings.json"
    original = AppSettings(
        window_width=1200,
        window_height=760,
        window_maximized=True,
    )
    save_settings(original, path=str(settings_file))

    loaded = load_settings(path=str(settings_file))

    assert loaded.window_width == 1200
    assert loaded.window_height == 760
    assert loaded.window_maximized is True


def test_load_settings_rejects_absurd_window_sizes(tmp_path) -> None:
    settings_file = tmp_path / "settings.json"
    settings_file.write_text(
        '{"window_width": 5, "window_height": "tall", "window_maximized": "yes"}',
        encoding="utf-8",
    )

    loaded = load_settings(path=str(settings_file))

    assert loaded.window_width == 1340
    assert loaded.window_height == 840
    assert loaded.window_maximized is False


def test_rename_account_references_updates_transfers_and_opening_balances() -> None:
    df, _ = normalize_dataframe(
        pd.DataFrame(
            [
                {"Date": "2026-01-01", "Type": "Income", "Account": "Old", "Amount": 100},
                {
                    "Date": "2026-01-02",
                    "Type": "Transfer",
                    "Account": "Old",
                    "Transfer To": "Savings",
                    "Amount": 40,
                },
                {
                    "Date": "2026-01-03",
                    "Type": "Transfer",
                    "Account": "Savings",
                    "Transfer To": "Old",
                    "Amount": 10,
                },
            ]
        )
    )
    renamed, balances = rename_account_references(
        df, {"Old": 100.0, "Savings": 25.0}, {"Old": "New"}
    )

    assert renamed["Account"].tolist() == ["New", "New", "Savings"]
    assert renamed["Transfer To"].tolist() == ["", "Savings", "New"]
    assert balances == {"New": 100.0, "Savings": 25.0}
    assert referenced_accounts(renamed) == {"New", "Savings"}


def test_read_csv_robust_handles_cp1252(tmp_path) -> None:
    path = tmp_path / "bank.csv"
    path.write_bytes(
        (
            "Date,Type,Category,Account,Amount,Description\n"
            "2026-01-01,Expense,Food,Cash,10,Café\n"
        ).encode("cp1252")
    )
    raw = read_csv_robust(str(path))
    assert raw.loc[0, "Description"] == "Café"


def test_backups_are_created_listed_and_pruned(tmp_path) -> None:
    df, _ = normalize_dataframe(
        pd.DataFrame(
            [{"Date": "2026-01-01", "Type": "Expense", "Amount": 10}]
        )
    )
    backup_dir = tmp_path / "backups"
    paths = [
        create_backup_from_dataframe(df, label=f"test-{index}", backup_dir=str(backup_dir))
        for index in range(5)
    ]
    for index, path in enumerate(paths):
        os.utime(path, (1_700_000_000 + index, 1_700_000_000 + index))

    assert len(list_backups(str(backup_dir))) == 5
    prune_backups(str(backup_dir), keep=3)
    remaining = list_backups(str(backup_dir))
    assert len(remaining) == 3
    assert set(remaining) == set(paths[-3:])


def test_daily_backup_is_created_once_per_day(tmp_path) -> None:
    source = tmp_path / "autosave.csv"
    source.write_text("Date,Type,Amount\n2026-01-01,Expense,10\n", encoding="utf-8")
    backup_dir = tmp_path / "backups"

    first = create_daily_backup(str(source), str(backup_dir))
    second = create_daily_backup(str(source), str(backup_dir))

    assert first is not None
    assert second is None
    assert len(list_backups(str(backup_dir))) == 1


def test_legacy_migration_skips_sample_but_keeps_real_data(tmp_path, monkeypatch) -> None:
    user_dir = tmp_path / "user"
    user_dir.mkdir()
    monkeypatch.setattr(models, "USER_DATA_DIR", str(user_dir))

    legacy = tmp_path / "legacy.csv"
    sample = tmp_path / "sample.csv"
    target = user_dir / "autosave.csv"
    content = "Date,Type,Amount\n2026-01-01,Expense,10\n"
    legacy.write_text(content, encoding="utf-8")
    sample.write_text(content, encoding="utf-8")

    assert (
        migrate_legacy_autosave(str(target), str(legacy), str(sample)) is False
    )
    assert not target.exists()

    expected = "Date,Type,Amount\n2026-01-01,Expense,99\n"
    legacy.write_text(expected, encoding="utf-8")
    assert migrate_legacy_autosave(str(target), str(legacy), str(sample)) is True
    assert target.read_text(encoding="utf-8") == expected
    # The migration moves the file so plaintext data does not linger in the repo.
    assert not legacy.exists()


def test_parse_amount_and_currency_csv_normalization() -> None:
    assert parse_amount("$1,234.50") == 1234.5
    assert parse_amount(" 45.25 ") == 45.25
    assert parse_amount(True) is None
    assert parse_amount(float("inf")) is None
    assert parse_amount("bad") is None

    raw = pd.DataFrame(
        [
            {"Date": "2026-01-01", "Type": "Income", "Amount": "$3,000.00", "Category": "Salary"},
            {"Date": "01/15/2026", "Type": "Expense", "Amount": "1,250.50", "Category": "Bills"},
            {"Date": "bad-date", "Type": "Expense", "Amount": "$10.00"},
        ]
    )
    norm, dropped = normalize_dataframe(raw)
    assert dropped == 1
    assert len(norm) == 2
    assert list(norm["Amount"]) == [3000.0, 1250.5]
    assert norm.loc[1, "Date"] == pd.Timestamp("2026-01-15")


def test_decimal_comma_amounts_keep_their_cents() -> None:
    assert parse_amount("12,50") == 12.5
    assert parse_amount("1.234,50") == 1234.5
    assert parse_amount("(1,234.50)") == -1234.5
    assert parse_amount("1 234,50") == 1234.5

    raw = pd.DataFrame(
        [
            {"Date": "2026-01-01", "Type": "Expense", "Amount": "12,50"},
            {"Date": "2026-01-02", "Type": "Expense", "Amount": "1.234,50"},
        ]
    )
    norm, report = normalize_dataframe_with_report(raw)
    assert norm["Amount"].tolist() == [12.5, 1234.5]
    assert report.warnings == []


def test_currency_text_and_arabic_indic_amounts_keep_their_value() -> None:
    assert parse_amount("SAR 45,00") == 45.0
    assert parse_amount("45 ر.س") == 45.0
    assert parse_amount("45 ريال") == 45.0
    assert parse_amount("١٢٫٥٠") == 12.5
    assert parse_amount("١٢٬٥٠٠٫٧٥") == 12500.75
    assert parse_amount("۴۵ ریال") == 45.0
    assert parse_amount("\u200f١٢٫٥٠\u200f") == 12.5
    assert parse_amount("SAR 1.234,50") == 1234.5

    raw = pd.DataFrame(
        [
            {
                "Date": "2026-01-01",
                "Type": "Expense",
                "Amount": "SAR 45,00",
            },
            {
                "Date": "2026-01-02",
                "Type": "Expense",
                "Amount": "45 ر.س",
            },
            {
                "Date": "2026-01-03",
                "Type": "Expense",
                "Amount": "١٢،٥٠",
            },
        ]
    )
    norm, report = normalize_dataframe_with_report(raw)
    assert norm["Amount"].tolist() == [45.0, 45.0, 12.5]
    assert report.dropped_rows == 0
    assert report.warnings == []


def test_leading_zero_amounts_are_decimals_not_thousands() -> None:
    assert parse_amount("0,500") == 0.5
    assert parse_amount("0.500") == 0.5
    assert parse_amount("00,500") == 0.5

    raw = pd.DataFrame(
        [
            {"Date": "2026-01-01", "Type": "Expense", "Amount": "0,500"},
            {"Date": "2026-01-02", "Type": "Expense", "Amount": "0,250"},
        ]
    )
    norm, report = normalize_dataframe_with_report(raw)
    assert norm["Amount"].tolist() == [0.5, 0.25]
    assert report.warnings == []


def test_ambiguous_thousands_amounts_are_reported() -> None:
    raw = pd.DataFrame(
        [{"Date": "2026-01-01", "Type": "Expense", "Amount": "1,234"}]
    )
    norm, report = normalize_dataframe_with_report(raw)
    assert norm.loc[0, "Amount"] == 1234.0
    assert any("1,234" in warning for warning in report.warnings)


def test_clear_decimal_evidence_avoids_thousands_warnings() -> None:
    us_raw = pd.DataFrame(
        [
            {"Date": "2026-01-01", "Type": "Expense", "Amount": "1,234"},
            {"Date": "2026-01-02", "Type": "Expense", "Amount": "12.50"},
        ]
    )
    us_norm, us_report = normalize_dataframe_with_report(us_raw)
    assert us_norm["Amount"].tolist() == [1234.0, 12.5]
    assert us_report.warnings == []

    eu_raw = pd.DataFrame(
        [
            {"Date": "2026-01-01", "Type": "Expense", "Amount": "1.234"},
            {"Date": "2026-01-02", "Type": "Expense", "Amount": "12,50"},
        ]
    )
    eu_norm, eu_report = normalize_dataframe_with_report(eu_raw)
    assert eu_norm["Amount"].tolist() == [1234.0, 12.5]
    assert eu_report.warnings == []


def test_dates_with_day_first_evidence_are_parsed_consistently() -> None:
    raw = pd.DataFrame(
        [
            {"Date": "03/04/2026", "Type": "Expense", "Amount": 10},
            {"Date": "13/04/2026", "Type": "Expense", "Amount": 10},
        ]
    )
    norm, report = normalize_dataframe_with_report(raw)
    assert norm["Date"].tolist() == [
        pd.Timestamp("2026-04-03"),
        pd.Timestamp("2026-04-13"),
    ]
    assert report.warnings == []


def test_ambiguous_dates_warn_about_month_first_reading() -> None:
    raw = pd.DataFrame(
        [{"Date": "03/04/2026", "Type": "Expense", "Amount": 10}]
    )
    norm, report = normalize_dataframe_with_report(raw)
    assert norm.loc[0, "Date"] == pd.Timestamp("2026-03-04")
    assert any("ambiguous" in warning.lower() for warning in report.warnings)


def test_read_csv_robust_handles_cp1256(tmp_path) -> None:
    rows = "\n".join(
        ["Date,Type,Category,Account,Amount,Description"]
        + [f"2026-01-0{index},Expense,Food,Cash,10,مصروف" for index in range(1, 6)]
    )
    path = tmp_path / "arabic.csv"
    path.write_bytes(rows.encode("cp1256"))

    raw = read_csv_robust(str(path))
    assert len(raw) == 5
    assert raw.loc[0, "Description"] == "مصروف"


def test_read_csv_robust_keeps_western_accents_in_cp1252(tmp_path) -> None:
    description = "Déjeuner à la campagne, déjà vu, café, thé, crème brûlée"
    text = (
        "Date,Type,Amount,Description\n"
        f'2026-01-01,Expense,10,"{description}"\n'
    )
    path = tmp_path / "french.csv"
    path.write_bytes(text.encode("cp1252"))

    raw = read_csv_robust(str(path))
    assert raw.loc[0, "Description"] == description


def test_semicolon_file_with_decimal_comma_parses(tmp_path) -> None:
    path = tmp_path / "euro.csv"
    path.write_text(
        "Date;Type;Category;Account;Amount;Description\n"
        "2026-03-01;Expense;Food;Cash;12,50;Lunch\n",
        encoding="utf-8",
    )
    raw = read_csv_robust(str(path))
    norm, _report = normalize_dataframe_with_report(raw)
    assert norm.loc[0, "Amount"] == 12.5


def test_rename_category_references_updates_empty_df_and_budgets() -> None:
    defaults = {"Food": 500.0, "Bills": 1000.0}
    monthly = {"2026-02": {"Food": 650.0}}
    out_df, new_defaults, new_monthly = rename_category_references(
        empty_dataframe(), defaults, monthly, {"Food": "Groceries"}
    )
    assert out_df.empty
    assert new_defaults == {"Groceries": 500.0, "Bills": 1000.0}
    assert new_monthly == {"2026-02": {"Groceries": 650.0}}

    df, _ = normalize_dataframe(
        pd.DataFrame([{"Date": "2026-01-01", "Type": "Expense", "Category": "Food", "Amount": 20}])
    )
    updated_df, _, _ = rename_category_references(df, defaults, monthly, {"Food": "Groceries"})
    assert updated_df.loc[0, "Category"] == "Groceries"
