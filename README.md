# Finance Tracker Pro

A desktop personal finance application built with PyQt6, pandas, and matplotlib, with optional OpenAI-powered insights and a built-in offline analytics engine.

Track income, expenses, savings goals, accounts, and monthly category budgets across a multi-page workspace (`Overview`, `Transactions`, `Budgets`, and `AI Hub`). Your transactions and preferences are automatically saved to `data/autosave.csv` and `data/settings.json` (`data/settings.json` is a local, git-ignored file).

---

## Features

- **Overview Dashboard**: KPI summary cards (Income, Expenses, Net Savings, Savings Rate), period filter, editable savings goal progress bar, account balances summary, recent transactions, monthly cash flow chart, and expense donut breakdown.
- **Transaction Workspace**: Add, edit, multi-select delete, undo changes, sort numerically/by date, and filter live by search text, type, category, account, or date range.
- **CSV Import & Export**: Import one or multiple CSV files with automatic validation and duplicate detection, or export your transactions and charts (`PNG`).
- **Per-Month Budgets**: Set default category limits, customize any month independently, and compare utilization with progress bars and a Budget vs. Actual chart.
- **AI Hub & Offline Analytics**: Financial insights, budget advisor, statistical outlier & duplicate-charge detector, auto-categorization, and persistent conversational assistant — works offline out of the box or with OpenAI-compatible APIs.
- **Persistent Settings**: Categories, accounts (including renaming across existing transactions), category budgets, savings goal, and AI settings are saved automatically.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the app

```bash
python src/main.py
```

### 3. Run tests

```bash
pytest
```

### Keyboard shortcuts

| Shortcut | Action |
| --- | --- |
| `Ctrl+N` | Add a transaction |
| `Ctrl+F` | Focus the transaction search box |
| `Ctrl+S` | Save immediately |
| `Ctrl+E` | Export CSV |
| `Ctrl+1` … `Ctrl+4` | Switch workspace pages |

---

## CSV Format

The app accepts CSV files with these columns:

```csv
Date,Type,Category,Account,Amount,Description
2026-01-01,Income,Salary,Bank,3000,Monthly salary
2026-01-02,Expense,Food,Cash,50,Groceries
2026-01-03,Expense,Transport,Card,20,Taxi
```

Required fields:

- `Date` (`YYYY-MM-DD`)
- `Type` (`Income` or `Expense`)
- `Amount` (positive numeric value)

Optional fields:

- `Category` (defaults to `Other`)
- `Account` (defaults to your first configured account)
- `Description` (optional)

The repo ships with a sample `data/autosave.csv` so you can try the app immediately.

---

## AI Setup (Optional)

You can configure your API key, model, and custom base URL directly inside the app via **Settings** (or **AI Hub → Configure AI**), which writes `ai_config.json` in the project root:

```json
{
  "api_key": "YOUR_OPENAI_API_KEY",
  "model": "gpt-4o-mini"
}
```

`ai_config.json` is git-ignored so an accidental commit cannot leak your key. Never commit an API key to the repository.

Or use environment variables:

```bash
setx OPENAI_API_KEY "your-key"
setx OPENAI_MODEL "gpt-4o-mini"
setx OPENAI_BASE_URL "https://your-endpoint"
```

When no API key is set (or quota is exceeded), all AI features automatically use the built-in offline statistical and rule-based engine.

---

## Requirements

- Python 3.10+
- PyQt6
- pandas
- matplotlib
- qtawesome
- openai (optional for online AI features)
