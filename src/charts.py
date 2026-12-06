"""Matplotlib chart rendering helpers for Finance Tracker Pro."""

from __future__ import annotations

from typing import Any

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from theme import (
    BG_CARD,
    BG_ELEVATED,
    BORDER_DEFAULT,
    BORDER_SUBTLE,
    BRAND_YELLOW,
    COLOR_AI,
    COLOR_EXPENSE,
    COLOR_INCOME,
    COLOR_TRANSFER,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)

BG_OUTER = BG_CARD
BG_PANEL = BG_CARD
GRID_COLOR = "#232B3B"
LINE_COLORS = [COLOR_TRANSFER, COLOR_EXPENSE, COLOR_INCOME]
PIE_COLORS = [
    COLOR_TRANSFER,
    COLOR_EXPENSE,
    BRAND_YELLOW,
    COLOR_INCOME,
    COLOR_AI,
    "#F472B6",
    "#22D3EE",
]


def _format_axis_currency(value: float, _pos: Any = None) -> str:
    """Format axis ticks compactly with dollar signs."""
    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    if abs_val >= 1_000_000:
        return f"{sign}${abs_val / 1_000_000:.1f}M"
    if abs_val >= 1_000:
        formatted = f"{abs_val / 1_000:.1f}".rstrip("0").rstrip(".")
        return f"{sign}${formatted}k"
    return f"{sign}${abs_val:,.0f}"


def _empty_axis(ax: Any, title: str, message: str) -> None:
    ax.set_facecolor(BG_PANEL)
    ax.set_title(
        title,
        loc="left",
        color=TEXT_PRIMARY,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        color=TEXT_MUTED,
        fontsize=10,
        transform=ax.transAxes,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _configure_layout(fig: Figure) -> None:
    """Use constrained layout only when the canvas is large enough to avoid zero-axis warnings."""
    width_in, height_in = fig.get_size_inches()
    if width_in >= 2.5 and height_in >= 2.0:
        fig.set_layout_engine("constrained")
    else:
        fig.set_layout_engine("none")


def render_overview_charts(fig: Figure, df: pd.DataFrame) -> None:
    """Render cash-flow trend and expense category breakdown on ``fig``."""
    fig.clear()
    fig.patch.set_facecolor(BG_OUTER)
    _configure_layout(fig)

    grid = fig.add_gridspec(2, 1, height_ratios=(1.15, 1.0), hspace=0.14)
    ax1 = fig.add_subplot(grid[0])
    ax2 = fig.add_subplot(grid[1])

    if df.empty:
        _empty_axis(ax1, "Monthly Cash Flow", "No transaction data yet")
        _empty_axis(ax2, "Expenses by Category", "Add transactions to see breakdown")
        return

    plot_df = df.copy()
    plot_df["Date"] = pd.to_datetime(plot_df["Date"], errors="coerce")
    plot_df["Amount"] = pd.to_numeric(plot_df["Amount"], errors="coerce")
    plot_df = plot_df.dropna(subset=["Date", "Amount"])

    if plot_df.empty:
        _empty_axis(ax1, "Monthly Cash Flow", "No valid transaction dates")
        _empty_axis(ax2, "Expenses by Category", "No valid expenses")
        return

    ax1.set_facecolor(BG_PANEL)
    ax1.set_title(
        "Monthly Cash Flow",
        loc="left",
        color=TEXT_PRIMARY,
        fontsize=11,
        fontweight="bold",
        pad=12,
    )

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
            width=0.58,
            edgecolor=BG_PANEL,
            linewidth=1.0,
            rot=0,
        )
    else:
        x_vals = list(range(len(monthly.index)))
        for col, color in zip(("Income", "Expense", "Savings"), LINE_COLORS):
            y_vals = monthly[col].astype(float).tolist()
            ax1.plot(
                x_vals,
                y_vals,
                color=color,
                linewidth=2.3,
                marker="o",
                markersize=4.5,
                markeredgecolor=BG_PANEL,
                markeredgewidth=1.0,
                label=col,
            )
            if col in ("Income", "Expense"):
                ax1.fill_between(x_vals, y_vals, 0, color=color, alpha=0.08)
        ax1.set_xticks(x_vals)
        ax1.set_xticklabels(list(monthly.index))

    ax1.axhline(0, color=BORDER_DEFAULT, linewidth=0.9)
    ax1.set_xlabel("")
    ax1.yaxis.set_major_formatter(FuncFormatter(_format_axis_currency))
    ax1.tick_params(colors=TEXT_SECONDARY, labelsize=8.5, length=0)
    ax1.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.75)
    ax1.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax1.spines[spine].set_visible(False)
    ax1.spines["bottom"].set_color(BORDER_SUBTLE)

    legend1 = ax1.legend(
        fontsize=8.2,
        loc="upper right",
        bbox_to_anchor=(1.0, 1.14),
        ncol=3,
        frameon=False,
        handlelength=1.2,
        columnspacing=1.2,
    )
    if legend1:
        for text in legend1.get_texts():
            text.set_color(TEXT_SECONDARY)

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
    ax2.set_title(
        "Expenses by Category",
        loc="left",
        color=TEXT_PRIMARY,
        fontsize=11,
        fontweight="bold",
        pad=10,
    )

    total_value = float(expenses.sum())
    colors = [PIE_COLORS[i % len(PIE_COLORS)] for i in range(len(expenses))]
    wedges, _ = ax2.pie(
        expenses.values,
        colors=colors,
        wedgeprops={"edgecolor": BG_PANEL, "linewidth": 2.2, "width": 0.33},
        startangle=90,
        center=(0, 0),
    )
    ax2.text(
        0,
        0.07,
        _format_axis_currency(total_value)
        if total_value >= 100_000
        else f"${total_value:,.0f}",
        ha="center",
        va="center",
        color=TEXT_PRIMARY,
        fontsize=9.2,
        fontweight="bold",
    )
    ax2.text(
        0,
        -0.14,
        "Total Spend",
        ha="center",
        va="center",
        color=TEXT_MUTED,
        fontsize=7.0,
    )
    legend_labels = [
        f"{cat}  ${val:,.0f} ({val / total_value * 100:.0f}%)"
        for cat, val in zip(expenses.index, expenses.values)
    ]
    ax2.legend(
        wedges,
        legend_labels,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=8,
        frameon=False,
        labelcolor=TEXT_SECONDARY,
        handlelength=0.9,
        handletextpad=0.6,
        labelspacing=0.6,
        borderaxespad=0.2,
    )


def render_budget_chart(fig: Figure, rows: list[dict[str, Any]]) -> None:
    """Render horizontal budget vs actual bars for categories with limits or spend."""
    fig.clear()
    fig.patch.set_facecolor(BG_OUTER)
    _configure_layout(fig)
    ax = fig.add_subplot(111)

    active = [row for row in rows if row["limit"] > 0 or row["spent"] > 0]
    if not active:
        _empty_axis(ax, "Budget Utilization", "No budgets or expenses to display")
        return

    active = active[:10][::-1]
    categories = [row["category"] for row in active]
    spent_vals = [row["spent"] for row in active]
    limit_vals = [row["limit"] for row in active]
    bar_colors = []
    for row in active:
        if row["status"] == "Over Budget":
            bar_colors.append(COLOR_EXPENSE)
        elif row["status"] == "Near Limit":
            bar_colors.append(BRAND_YELLOW)
        elif row["status"] == "No Budget":
            bar_colors.append(COLOR_TRANSFER)
        else:
            bar_colors.append(COLOR_INCOME)

    ax.set_facecolor(BG_PANEL)
    ax.set_title(
        "Budget Utilization",
        loc="left",
        color=TEXT_PRIMARY,
        fontsize=11,
        fontweight="bold",
        pad=12,
    )

    y_pos = list(range(len(categories)))
    ax.barh(
        y_pos,
        limit_vals,
        height=0.58,
        color=BG_ELEVATED,
        edgecolor=BORDER_DEFAULT,
        linewidth=1.0,
        label="Budget Target",
    )
    ax.barh(y_pos, spent_vals, height=0.38, color=bar_colors, label="Spent")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(categories, color=TEXT_PRIMARY, fontsize=9)
    ax.xaxis.set_major_formatter(FuncFormatter(_format_axis_currency))
    ax.tick_params(axis="x", colors=TEXT_SECONDARY, labelsize=8.5, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.7, alpha=0.75)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(BORDER_SUBTLE)

    legend = ax.legend(
        fontsize=8.2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=2,
        frameon=False,
        labelcolor=TEXT_SECONDARY,
        handlelength=1.2,
        columnspacing=1.4,
    )
    if legend:
        for text in legend.get_texts():
            text.set_color(TEXT_SECONDARY)
