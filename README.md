# Finance Tracker

A desktop personal finance application built with PyQt6, pandas, and matplotlib, with optional Google Gemini-powered insights and a built-in offline analytics engine.

Track income, expenses, transfers, savings goals, accounts, and monthly category budgets across a multi-page workspace (`Overview`, `Transactions`, `Budgets`, and `AI Hub`). Live data is stored in your user profile, separate from the repository, and automatic backups protect against mistakes.

---

## Features

- **Overview Dashboard**: KPI summary cards (Income, Expenses, Net Savings, Savings Rate), period filter, editable savings goal progress bar, account balances summary, recent transactions, monthly cash flow chart, and expense donut breakdown.
- **Transaction Workspace**: Add, edit, duplicate to today, bulk-categorize or auto-tag selected rows, multi-select delete, undo changes (`Ctrl+Z` in table), sort numerically/by date, and filter live by search text, type, category, account, or date range. Right-click rows for quick actions and multi-select totals.
- **Transfers & Opening Balances**: Move money between accounts without counting it as income/expense, and set each account's starting balance for accurate totals.
- **CSV Import & Export**: Import one or multiple CSV files with automatic validation, decimal-point, decimal-comma, currency-decorated, and Arabic-Indic amounts (`$1,234.50`, `12,50`, `1.234,50`, `SAR 45,00`, `١٢٫٥٠`), consistent date-order handling, and duplicate detection, or export your transactions and charts (`PNG`).
- **Per-Month Budgets**: Set default category limits, customize any month independently, and compare utilization with progress bars and a Budget vs. Actual chart.
- **Backups & Restore**: One automatic snapshot per day plus manual and pre-import/pre-clear backups (last 12 kept). Restore any backup from **Data Tools → Restore Backup**.
- **AI Hub & Offline Analytics**: Financial insights, budget advisor, Anomaly Check (robust outliers and duplicate charges), auto-categorization, and persistent conversational assistant. Works offline out of the box or with a Google Gemini API key.
- **Persistent Settings**: Categories, accounts (including renaming across existing transactions, transfers, and opening balances), category budgets, savings goal, AI settings, and the startup update-check preference are saved automatically.
- **App Lock & Encryption**: Optionally protect startup with a local password or PIN (**Configure → Security & App Lock...**), encrypt `autosave.csv`, `settings.json`, `ai_config.json`, and backups at rest, and lock anytime with `Ctrl+L`.

---

## Quick Start

### 1. Install dependencies

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the app

```bash
python src/main.py
```

### 3. Run tests

```bash
pip install -r requirements-dev.txt
pytest
ruff check src tests
mypy src
```

### Keyboard shortcuts

| Shortcut | Action |
| --- | --- |
| `Ctrl+N` | Add a transaction |
| `Ctrl+F` | Focus the transaction search box |
| `Ctrl+S` | Save immediately |
| `Ctrl+E` | Export CSV |
| `Ctrl+L` | Lock app (or open Security setup) |
| `Ctrl+1` … `Ctrl+4` | Switch workspace pages |

---

## Where Your Data Lives

Live data is stored outside the repository:

| Platform | Folder |
| --- | --- |
| Windows | `%APPDATA%\FinanceTrackerPro` |
| macOS | `~/Library/Application Support/FinanceTrackerPro` |
| Linux | `${XDG_DATA_HOME:-~/.local/share}/FinanceTrackerPro` |

The `FinanceTrackerPro` folder name is kept for compatibility with existing installs; renaming it would hide your current ledger from the app.

Files:

- `autosave.csv` — your transactions
- `settings.json` — categories, accounts, budgets, opening balances, savings goal, update-check preference
- `ai_config.json` — optional AI credentials
- `security.json` — optional salted scrypt password verifier and encryption metadata
- `backups/` — timestamped snapshots (newest 12 kept)
- `error.log` — unexpected-error details, written only when a crash is caught

New App Lock passwords and PINs must be at least 8 characters; existing shorter PINs continue to work. There is no password reset: keep backups and remember the password, because losing `security.json` means encrypted files cannot be opened. Interrupted App Lock changes are recovered on the next start; the app writes the ledger before committing `security.json` so a crash cannot lock you out of your data. If a change fails partway, the error names the password that still opens the ledger. After unlocking, older installations with a short PIN or weaker scrypt settings get a one-time offer to change the password and upgrade protection.

Set `FINANCE_TRACKER_DATA_DIR` to use a different folder (handy for portable installs).

If `autosave.csv` cannot be read, the app preserves it as `autosave.corrupt-<timestamp>.csv` and shows a warning instead of overwriting it. When only some rows are invalid, the valid rows load and a `autosave.partial-<timestamp>.csv` copy keeps the original file. Both cases report exactly how many rows were skipped and why.

Existing data from `data/autosave.csv`, `data/settings.json`, and a project-root `ai_config.json` is migrated automatically the first time the new version starts. The bundled `examples/sample.csv` is **not** migrated; use **Data Tools → Load Sample Data** to try the app with example transactions. The `data/*.csv` path is gitignored so live ledgers are never committed.

---

## CSV Format

The app accepts CSV files with these columns:

```csv
Date,Type,Category,Account,Transfer To,Amount,Description
2026-01-01,Income,Salary,Bank,,3000,Monthly salary
2026-01-02,Expense,Food,Cash,,50,Groceries
2026-01-03,Transfer,Transfer,Cash,Bank,100,Move to savings
```

Required fields:

- `Date` (`YYYY-MM-DD`)
- `Type` (`Income`, `Expense`, or `Transfer`)
- `Amount` (positive numeric value)

Optional fields:

- `Category` (defaults to `Other`)
- `Account` (defaults to your first configured account)
- `Transfer To` (required for `Transfer` rows; must differ from `Account`)
- `Description` (optional)

Imports accept UTF-8 (with or without BOM), UTF-16, and common single-byte encodings such as `cp1252` and Arabic `cp1256`. Comma, semicolon, tab, and pipe delimiters are detected automatically, so Excel exports work as-is. Amounts may use a decimal point or a decimal comma (`12.50`, `12,50`, `1.234,50`); currency decoration such as `SAR`, `ر.س`, `ريال`, `$`, or `﷼` is ignored, and Arabic-Indic/Persian digits are accepted (`١٢٫٥٠`). A leading zero makes the separator unambiguous, so `0,500` is read as `0.5`; ambiguous 3-digit groups such as `1,234` are reported in the import summary. Dates such as `03/04/2026` are ambiguous: they are read month-first unless another value (such as `13/04/2026`) makes the file's order explicit, and the import summary warns when the order is unclear. Prefer `YYYY-MM-DD` dates. Duplicate detection is multiplicity-aware: an incoming row is skipped only when an identical row is already present, so two genuinely identical purchases on the same day are both kept. Common export headers are recognized too, including `Transaction Date`, `Transaction Type`, `Category Name`, `Account Name`, `To Account`, `Transaction Amount`, `Memo`, and `Payee`.

CSV exports are written as UTF-8 with a BOM so Excel on Windows displays accented descriptions correctly.

---

## AI Setup (Optional)

You can configure your API key, model, and custom base URL directly inside the app via **Settings** (or **AI Hub → Configure AI**). The settings are written to `ai_config.json` in your user data folder.

Custom base URLs must use `https://`. Plain `http://` is accepted only for `localhost`, `127.0.0.1`, or `::1` (for local proxies or servers). A URL without a scheme, or an insecure remote URL, is rejected and online AI stays off rather than falling back to another endpoint.

Or use environment variables:

```bash
setx GEMINI_API_KEY "your-key"
setx GEMINI_MODEL "gemini-3.6-flash"
setx GEMINI_BASE_URL "https://your-endpoint"
```

When no API key is set (or quota is exceeded), all AI features automatically use the built-in offline statistical and rule-based engine. The offline engine does not require the `google-genai` package (and online Gemini requests also fall back to the built-in HTTPS REST client if `google-genai` is not installed).

Never commit an API key to the repository.

---

## Privacy

Finance Tracker is local-first:

- Your ledger, settings, backups, and AI configuration stay in your user data folder and are never uploaded. Online AI is the only feature that sends transaction data, and only when you configure it.
- The built-in offline analytics engine makes no network requests.
- When online AI is configured, the prompt sent to your chosen endpoint includes a summary of the relevant transactions (for example recent rows, category totals, budgets, and descriptions). That endpoint's privacy policy then applies.
- The API key is stored in `ai_config.json` (encrypted when App Lock encryption is enabled, otherwise plain text). If you prefer not to store it on disk, use the `GEMINI_API_KEY` environment variable instead.
- The startup update check downloads a small version file from GitHub and sends only the app name and version. You can turn it off in **Settings** for a fully offline app. There is no telemetry or usage tracking.

---

## Requirements

- Python 3.10+
- PyQt6
- pandas
- matplotlib
- qtawesome
- cryptography (for at-rest encryption with App Lock)
- google-genai (optional; only needed for SDK-based Gemini requests, with built-in REST fallback)
