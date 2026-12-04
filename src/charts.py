"""Matplotlib chart rendering helpers for Finance Tracker Pro."""

from __future__ import annotations

from typing import Any

import pandas as pd
from matplotlib.figure import Figure

BG_OUTER = "#121212"
BG_PANEL = "#161616"
GRID_COLOR = "#252525"
LINE_COLORS = ["#00c8ff", "#ff4d6d", "#7cff6b"]
PIE_COLORS = [
    "#00c8ff",
    "#ff4d6d",
    "#FFCC00",
    "#7cff6b",
    "#b388ff",
    "#ff8fab",
    "#4dd0e1",
]


def _empty_axis(ax: Any, title: str, message: str) -> None:
    ax.set_facecolor(BG_PANEL)
    ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=10)
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        color="#888888",
        fontsize=10,
        transform=ax.transAxes,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def render_overview_charts(fig: Figure, df: pd.DataFrame) -> None:
    """Render cash-flow trend and expense category breakdown on ``fig``."""
    fig.clear()
    fig.patch.set_facecolor(BG_OUTER)
    fig.set_layout_engine("constrained")

    grid = fig.add_gridspec(2, 1, height_ratios=(1.15, 1.0))
    ax1 = fig.add_subplot(grid[0])
    ax2 = fig.add_subplot(grid[1])

    if df.empty:
        _empty_axis(ax1, "Cash Flow", "No transaction data yet")
        _empty_axis(ax2, "Expenses by Category", "Add transactions to see breakdown")
        return

    plot_df = df.copy()
    plot_df["Date"] = pd.to_datetime(plot_df["Date"], errors="coerce")
    plot_df["Amount"] = pd.to_numeric(plot_df["Amount"], errors="coerce")
    plot_df = plot_df.dropna(subset=["Date", "Amount"])

    if plot_df.empty:
        _empty_axis(ax1, "Cash Flow", "No valid transaction dates")
        _empty_axis(ax2, "Expenses by Category", "No valid expenses")
        return

    ax1.set_facecolor(BG_PANEL)
    ax1.set_title("Monthly Cash Flow", color="white", fontsize=11, fontweight="bold", pad=10)

    month_index = plot_df["Date"].dt.to_period("M")
    monthly = (
        plot_df.groupby([month_index, "Type"])["Amount"]
        .sum()
        .unstack(fill_value=0.0)
        .sort_index()
    )
    monthly["Savings"] = monthly.get("Income", 0.0) - monthly.get("Expense", 0.0)
    monthly = monthly.reindex(columns=["Income", "Expense", "Savings"], fill_value=0.0)
    monthly.index = monthly.index.astype(str)

    if len(monthly) <= 2:
        monthly.plot(
            kind="bar",
            ax=ax1,
            color=LINE_COLORS,
            width=0.62,
            edgecolor="#121212",
            rot=0,
        )
    else:
        monthly.plot(
            ax=ax1,
            color=LINE_COLORS,
            linewidth=2.2,
            marker="o",
            markersize=4,
        )

    ax1.axhline(0, color="#444444", linewidth=0.8)
    ax1.set_xlabel("")
    ax1.tick_params(colors="#aaaaaa", labelsize=8)
    ax1.grid(axis="y", color=GRID_COLOR, alpha=0.9)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax1.spines[spine].set_color("#333333")

    legend1 = ax1.legend(fontsize=8, loc="lower left", frameon=True)
    if legend1:
        legend1.get_frame().set_facecolor(BG_PANEL)
        legend1.get_frame().set_edgecolor("#333333")
        for text in legend1.get_texts():
            text.set_color("white")

    # Expense donut chart
    expenses = (
        plot_df.loc[plot_df["Type"] == "Expense"]
        .groupby("Category")["Amount"]
        .sum()
        .astype(float)
        .sort_values(ascending=False)
    )
    expenses = expenses[expenses > 0]

    if expenses.empty:
        _empty_axis(ax2, "Expenses by Category", "No expenses recorded")
        return

    if len(expenses) > 6:
        top = expenses.iloc[:5]
        other_sum = float(expenses.iloc[5:].sum())
        if other_sum > 0:
            top = pd.concat([top, pd.Series({"Other (Combined)": other_sum})])
        expenses = top

    ax2.set_facecolor(BG_PANEL)
    ax2.set_title("Expenses by Category", color="white", fontsize=11, fontweight="bold", pad=10)

    total_value = float(expenses.sum())
    colors = [PIE_COLORS[i % len(PIE_COLORS)] for i in range(len(expenses))]
    wedges, _ = ax2.pie(
        expenses.values,
        colors=colors,
        wedgeprops={"edgecolor": BG_PANEL, "linewidth": 2.0, "width": 0.44},
        startangle=90,
        center=(0, 0),
    )
    ax2.text(
        0,
        0,
        f"${total_value:,.0f}\nTotal",
        ha="center",
        va="center",
        color="white",
        fontsize=9,
        fontweight="bold",
    )
    legend_labels = [
        f"{cat}: ${val:,.0f} ({val / total_value * 100:.0f}%)"
        for cat, val in zip(expenses.index, expenses.values)
    ]
    ax2.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        fontsize=7.5,
        frameon=False,
        labelcolor="white",
        handlelength=1.0,
        handletextpad=0.5,
        borderaxespad=0.2,
    )


def render_budget_chart(fig: Figure, rows: list[dict[str, Any]]) -> None:
    """Render horizontal budget vs actual bars for categories with limits or spend."""
    fig.clear()
    fig.patch.set_facecolor(BG_OUTER)
    fig.set_layout_engine("constrained")
    ax = fig.add_subplot(111)

    active = [row for row in rows if row["limit"] > 0 or row["spent"] > 0]
    if not active:
        _empty_axis(ax, "Budget vs Actual", "No budgets or expenses to display")
        return

    active = active[:10][::-1]
    categories = [row["category"] for row in active]
    spent_vals = [row["spent"] for row in active]
    limit_vals = [row["limit"] for row in active]
    bar_colors = []
    for row in active:
        if row["status"] == "Over Budget":
            bar_colors.append("#ff4d6d")
        elif row["status"] == "Near Limit":
            bar_colors.append("#FFCC00")
        elif row["status"] == "No Budget":
            bar_colors.append("#00c8ff")
        else:
            bar_colors.append("#7cff6b")

    ax.set_facecolor(BG_PANEL)
    ax.set_title("Budget Utilization", color="white", fontsize=11, fontweight="bold", pad=10)

    y_pos = list(range(len(categories)))
    ax.barh(
        y_pos,
        limit_vals,
        height=0.58,
        color="#333333",
        edgecolor="#5a5a5a",
        label="Budget Target",
    )
    ax.barh(y_pos, spent_vals, height=0.38, color=bar_colors, label="Spent")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(categories, color="white", fontsize=9)
    ax.tick_params(axis="x", colors="#aaaaaa", labelsize=8)
    ax.grid(axis="x", color=GRID_COLOR, alpha=0.9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#333333")

    legend = ax.legend(
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        frameon=False,
        labelcolor="white",
        handlelength=1.2,
        columnspacing=1.4,
    )
    if legend:
        legend.get_frame().set_facecolor(BG_PANEL)
