"""
Two-panel plot:
  Plot 1 — Allocation timeline
    SPX price (log) with shading and per-strategy allocation strips showing
    when Majority, CAPE-only, Macro-only and Faber-only switch to BAA.

  Plot 2 — Cumulative returns
    $1 growth from Jan 1983: Buy-and-hold SPY vs three model strategies.
    SPY return  = price change + 2% annual dividend.
    BAA return  = yield/12 + duration x price-from-yield-change (D = 7yr).

Signal computation:
  At each December year T, compute rule signals using all annual data 1962..T
  as the training window (expanding window, no label purging).
  Requires MIN_TRAIN_OBS prior observations, so first signal is Dec 1982.
  Simulation therefore starts Jan 1983.

Regions:
  In-sample  : 1983-1987  (rules selected based on OOS performance — look-ahead)
  OOS        : 1988-2020  (purged walk-forward evaluation period)
  Extended   : 2021-2026  (signals computed from actual data, no forward returns yet)

Run from the repository root:
    python src/plot_returns.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT         = Path(__file__).resolve().parents[1]
MONTHLY_PATH = ROOT / "all_data.xlsx"
OUT_ALLOC    = ROOT / "results" / "plot_allocation.png"
OUT_RETURNS  = ROOT / "results" / "plot_returns.png"

BOND_DURATION    = 7.0   # modified duration for BAA corporates (years)
DIV_YIELD_ANNUAL = 0.02  # approximate S&P 500 dividend yield

C_SPY      = "#1f2b3e"
C_MAJORITY = "#f28e2b"
C_CAPE     = "#e15759"
C_MACRO    = "#59a14f"
C_FABER    = "#4e79a7"
C_GREY     = "#bab0ac"

OOS_START = pd.Timestamp("1988-01-01")   # first OOS fold allocation year
OOS_END   = pd.Timestamp("2020-12-31")   # last OOS fold signal


# ---------------------------------------------------------------------------
# Signal computation (full history, expanding window)
# ---------------------------------------------------------------------------

def compute_all_signals() -> pd.DataFrame:
    """
    For every December from 1982 to the latest available annual data point,
    compute the three rule signals using all prior annual data as the training
    window.  Returns a DataFrame indexed by *allocation year* (signal year + 1)
    with columns w_majority, w_cape, w_macro, w_faber.
    """
    sys.path.insert(0, str(Path(__file__).parent))
    from rule_data_utils import (
        load_annual_data, make_features, MIN_TRAIN_OBS, DEFAULT_DATA_PATH,
    )
    from combined_rules import (
        build_faber_signals, percentile_rule_fires,
        PERCENTILE_RULES, load_monthly_spx, DEFAULT_MONTHLY_PATH,
    )

    annual_df   = load_annual_data(DEFAULT_DATA_PATH)
    features    = make_features(annual_df)
    monthly_spx = load_monthly_spx(DEFAULT_MONTHLY_PATH)
    X           = features
    faber_dict  = build_faber_signals(monthly_spx, X.index)

    rows = []
    for pos in range(MIN_TRAIN_OBS, len(X)):
        test_date = X.index[pos]
        X_train   = X.iloc[:pos]     # all data before this year
        x_test    = X.iloc[pos]

        f = faber_dict.get(test_date, False)
        m = percentile_rule_fires(PERCENTILE_RULES[0], X_train, x_test)
        c = percentile_rule_fires(PERCENTILE_RULES[1], X_train, x_test)
        n = int(f) + int(m) + int(c)

        rows.append({
            "signal_year":  test_date.year,
            "alloc_year":   test_date.year + 1,
            "w_majority":   float(n >= 2),
            "w_cape":       float(c),
            "w_macro":      float(m),
            "w_faber":      float(f),
            "n_firing":     n,
        })

    return pd.DataFrame(rows).set_index("alloc_year")


def build_monthly_weights(
    signals: pd.DataFrame,
    weight_col: str,
    monthly_index: pd.DatetimeIndex,
) -> pd.Series:
    """Map allocation year → BAA weight for every month in that year."""
    annual_map = signals[weight_col].to_dict()
    return pd.Series(
        [annual_map.get(d.year, 0.0) for d in monthly_index],
        index=monthly_index,
    )


# ---------------------------------------------------------------------------
# Monthly return construction
# ---------------------------------------------------------------------------

def load_monthly() -> pd.DataFrame:
    df = pd.read_excel(MONTHLY_PATH, sheet_name="Raw Data")
    dates = (
        pd.to_datetime({"year": df["Year"].astype(int),
                        "month": df["Month"].astype(int), "day": 1})
        + pd.offsets.MonthEnd(0)
    )
    return df.assign(date=dates).set_index("date").sort_index()


def monthly_returns(monthly: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    SPY  : price change + constant 2%/yr dividend.
    BAA  : monthly coupon (yield/12) + capital gain from yield shift (duration proxy).
    """
    spy_ret = monthly["spx"].pct_change() + DIV_YIELD_ANNUAL / 12
    baa_coupon = monthly["baa"] / 12 / 100
    baa_cap    = -BOND_DURATION * monthly["baa"].diff() / 100
    baa_ret    = baa_coupon + baa_cap
    return spy_ret, baa_ret


# ---------------------------------------------------------------------------
# Portfolio simulation
# ---------------------------------------------------------------------------

def simulate(
    index: pd.DatetimeIndex,
    spy_ret: pd.Series,
    baa_ret: pd.Series,
    weights: pd.Series,
) -> pd.Series:
    wealth = 1.0
    vals: list[float] = []
    for d in index:
        w = weights.get(d, 0.0)
        s = spy_ret.get(d, np.nan)
        b = baa_ret.get(d, np.nan)
        if pd.isna(s) or pd.isna(b):
            vals.append(wealth)
            continue
        wealth *= 1 + (1 - w) * s + w * b
        vals.append(wealth)
    return pd.Series(vals, index=index)


def summary_stats(series: pd.Series) -> tuple[float, float, float]:
    """Returns (CAGR %, max drawdown %, final value)."""
    n_years = len(series) / 12
    cagr    = (series.iloc[-1] / series.iloc[0]) ** (1 / n_years) - 1
    running_max = series.cummax()
    max_dd  = ((series - running_max) / running_max).min()
    return cagr * 100, max_dd * 100, series.iloc[-1]


# ---------------------------------------------------------------------------
# Shared helper: shade OOS regions on an axes
# ---------------------------------------------------------------------------

def annotate_regions(ax: plt.Axes, y_text_frac: float = 0.05) -> None:
    ylim = ax.get_ylim()
    y_text = ylim[0] + (ylim[1] - ylim[0]) * y_text_frac
    ax.axvspan(pd.Timestamp("1983-01-01"), OOS_START,
               color="#dddddd", alpha=0.35, zorder=0, label="In-sample")
    ax.axvline(OOS_START, color="grey", lw=0.9, ls="--")
    ax.axvline(OOS_END,   color="grey", lw=0.9, ls="--")
    ax.text(pd.Timestamp("1983-09-01"), y_text, "in-sample",
            fontsize=7, color="grey", va="bottom")
    ax.text(OOS_START + pd.Timedelta(days=60), y_text, "OOS",
            fontsize=7, color="grey", va="bottom")
    ax.text(OOS_END + pd.Timedelta(days=60), y_text, "extended",
            fontsize=7, color="grey", va="bottom")


# ---------------------------------------------------------------------------
# Plot 1: Allocation timeline
# ---------------------------------------------------------------------------

def plot_allocation(monthly: pd.DataFrame, signals: pd.DataFrame) -> None:
    sim_start = pd.Timestamp("1983-01-31")
    idx = monthly.index[monthly.index >= sim_start]
    spx = monthly["spx"].reindex(idx)

    strategies = {
        "Majority (2+ rules)": ("w_majority", C_MAJORITY),
        "CAPE rule only":      ("w_cape",     C_CAPE),
        "Macro rule only":     ("w_macro",    C_MACRO),
        "Faber rule only":     ("w_faber",    C_FABER),
    }

    alloc: dict[str, pd.Series] = {
        name: build_monthly_weights(signals, col, idx)
        for name, (col, _) in strategies.items()
    }

    fig, (ax_spx, ax_strip) = plt.subplots(
        2, 1, figsize=(16, 8),
        gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )
    fig.suptitle(
        "Model Allocation: When Each Strategy Switches from SPY to BAA (1983-2026)",
        fontsize=13, fontweight="bold",
    )

    # SPX price line
    ax_spx.semilogy(spx.index, spx.values, color=C_SPY, lw=1.4, label="S&P 500")

    # Shade Majority periods on SPX panel
    def shade_series(ax, series, color, alpha, label):
        in_r, start, first = False, None, True
        for d, v in zip(series.index, series.values):
            if v > 0 and not in_r:
                start, in_r = d, True
            elif v == 0 and in_r:
                kw = {"label": label} if first else {}
                ax.axvspan(start, d, color=color, alpha=alpha, linewidth=0, **kw)
                first, in_r = False, False
        if in_r:
            kw = {"label": label} if first else {}
            ax.axvspan(start, series.index[-1], color=color, alpha=alpha,
                       linewidth=0, **kw)

    shade_series(ax_spx, alloc["Majority (2+ rules)"],
                 C_MAJORITY, 0.25, "Majority in BAA")

    ax_spx.set_ylabel("S&P 500 (log scale)", fontsize=9)
    ax_spx.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax_spx.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_spx.legend(loc="upper left", fontsize=8, ncol=2)
    ax_spx.grid(axis="y", color="lightgrey", lw=0.5)
    ax_spx.spines["top"].set_visible(False)
    ax_spx.spines["right"].set_visible(False)
    ax_spx.tick_params(labelsize=8)

    # Region markers on SPX panel
    ax_spx.axvline(OOS_START, color="grey", lw=0.9, ls="--")
    ax_spx.axvline(OOS_END,   color="grey", lw=0.9, ls="--")
    ax_spx.axvspan(pd.Timestamp("1983-01-01"), OOS_START,
                   color="#dddddd", alpha=0.30, zorder=0)
    ax_spx.text(pd.Timestamp("1983-09-01"), spx.dropna().min() * 1.5,
                "in-sample", fontsize=7, color="grey")
    ax_spx.text(OOS_START + pd.Timedelta(days=60), spx.dropna().min() * 1.5,
                "OOS", fontsize=7, color="grey")
    ax_spx.text(OOS_END + pd.Timedelta(days=60), spx.dropna().min() * 1.5,
                "extended", fontsize=7, color="grey")

    # Allocation strips
    n_strats = len(strategies)
    y_ticks, y_labels = [], []
    for i, (name, (col, color)) in enumerate(strategies.items()):
        y = n_strats - i
        y_ticks.append(y)
        y_labels.append(name)
        w = alloc[name]
        # grey baseline
        ax_strip.fill_between(w.index, [y - 0.4] * len(w), [y + 0.4] * len(w),
                               color=C_GREY, alpha=0.15, linewidth=0)
        # coloured when in BAA
        in_r, start = False, None
        for d, v in zip(w.index, w.values):
            if v > 0 and not in_r:
                start, in_r = d, True
            elif v == 0 and in_r:
                ax_strip.fill_between([start, d], [y - 0.4, y - 0.4],
                                      [y + 0.4, y + 0.4],
                                      color=color, alpha=0.85, linewidth=0)
                in_r = False
        if in_r:
            ax_strip.fill_between([start, idx[-1]], [y - 0.4, y - 0.4],
                                  [y + 0.4, y + 0.4],
                                  color=color, alpha=0.85, linewidth=0)

    ax_strip.set_yticks(y_ticks)
    ax_strip.set_yticklabels(y_labels, fontsize=8)
    ax_strip.set_ylim(0.4, n_strats + 0.6)
    ax_strip.set_xlabel("Year", fontsize=9)
    ax_strip.spines["top"].set_visible(False)
    ax_strip.spines["right"].set_visible(False)
    ax_strip.tick_params(axis="x", labelsize=8)
    ax_strip.axvline(OOS_START, color="grey", lw=0.9, ls="--")
    ax_strip.axvline(OOS_END,   color="grey", lw=0.9, ls="--")

    patches = [
        mpatches.Patch(color=C_MAJORITY, label="Majority in BAA"),
        mpatches.Patch(color=C_CAPE,     label="CAPE in BAA"),
        mpatches.Patch(color=C_MACRO,    label="Macro in BAA"),
        mpatches.Patch(color=C_FABER,    label="Faber in BAA"),
        mpatches.Patch(color=C_GREY,     label="In SPY"),
    ]
    ax_strip.legend(handles=patches, loc="lower left", fontsize=7,
                    ncol=5, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(OUT_ALLOC, dpi=150, bbox_inches="tight")
    print("Saved: %s" % OUT_ALLOC)


# ---------------------------------------------------------------------------
# Plot 2: Cumulative returns
# ---------------------------------------------------------------------------

def plot_returns(monthly: pd.DataFrame, signals: pd.DataFrame) -> None:
    sim_start = pd.Timestamp("1983-01-31")
    idx = monthly.index[monthly.index >= sim_start]

    spy_ret, baa_ret = monthly_returns(monthly)

    strategies = {
        "Buy & Hold SPY":      (None,         C_SPY),
        "Majority (2+ rules)": ("w_majority", C_MAJORITY),
        "CAPE rule only":      ("w_cape",     C_CAPE),
        "Macro rule only":     ("w_macro",    C_MACRO),
    }

    portfolios: dict[str, pd.Series] = {}
    for name, (col, _) in strategies.items():
        if col is None:
            weights = pd.Series(0.0, index=idx)
        else:
            weights = build_monthly_weights(signals, col, idx)
        portfolios[name] = simulate(idx, spy_ret, baa_ret, weights)

    fig, ax = plt.subplots(figsize=(16, 7))
    fig.suptitle(
        "Cumulative Returns: Model Strategies vs Buy & Hold SPY (1983-2026)",
        fontsize=13, fontweight="bold",
    )

    line_styles = {
        "Buy & Hold SPY":      ("-",  2.2),
        "Majority (2+ rules)": ("-",  2.0),
        "CAPE rule only":      ("--", 1.5),
        "Macro rule only":     ("--", 1.5),
    }

    for name, (col, color) in strategies.items():
        series = portfolios[name]
        cagr, mdd, final = summary_stats(series)
        ls, lw = line_styles[name]
        label = "%s    CAGR %.1f%%  |  MaxDD %.0f%%  |  $%.0f" % (
            name, cagr, mdd, final)
        ax.plot(series.index, series.values, label=label,
                color=color, lw=lw, ls=ls)

    # Orange tint when Majority is in BAA
    maj_w = build_monthly_weights(signals, "w_majority", idx)
    in_r, start, first = False, None, True
    for d, v in zip(maj_w.index, maj_w.values):
        if v > 0 and not in_r:
            start, in_r = d, True
        elif v == 0 and in_r:
            kw = {"label": "Majority in BAA"} if first else {}
            ax.axvspan(start, d, color=C_MAJORITY, alpha=0.10, linewidth=0, **kw)
            first, in_r = False, False
    if in_r:
        ax.axvspan(start, idx[-1], color=C_MAJORITY, alpha=0.10, linewidth=0)

    # Region markers
    ax.axvspan(sim_start, OOS_START, color="#dddddd", alpha=0.35, zorder=0)
    ax.axvline(OOS_START, color="grey", lw=0.9, ls="--")
    ax.axvline(OOS_END,   color="grey", lw=0.9, ls="--")
    ylim = ax.get_ylim()
    y_text = ylim[0] + (ylim[1] - ylim[0]) * 0.03
    ax.text(pd.Timestamp("1983-09-01"), y_text, "in-sample",
            fontsize=7, color="grey", va="bottom")
    ax.text(OOS_START + pd.Timedelta(days=60), y_text, "OOS",
            fontsize=7, color="grey", va="bottom")
    ax.text(OOS_END + pd.Timedelta(days=60), y_text, "extended",
            fontsize=7, color="grey", va="bottom")

    ax.set_ylabel("Portfolio value ($1 invested Jan 1983)", fontsize=9)
    ax.set_xlabel("Year", fontsize=9)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(axis="y", color="lightgrey", lw=0.5, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)

    fig.text(
        0.99, 0.01,
        "SPY = price return + 2% dividend.  "
        "BAA = yield/12 + duration x yield-change (D=7yr).  "
        "Signal at Dec T drives allocation Jan-Dec T+1.  "
        "Signals computed with expanding window (no label purging).",
        ha="right", fontsize=7, color="grey",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(OUT_RETURNS, dpi=150, bbox_inches="tight")
    print("Saved: %s" % OUT_RETURNS)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Computing signals for all years (1982 onward)...")
    signals = compute_all_signals()
    print("  Signal years: %d - %d" % (
        signals.index.min(), signals.index.max()))
    print("  Majority fires in: %s" % sorted(
        signals.index[signals["w_majority"] > 0].tolist()))

    monthly = load_monthly()

    print("Generating allocation plot...")
    plot_allocation(monthly, signals)

    print("Generating returns plot...")
    plot_returns(monthly, signals)

    plt.show()


if __name__ == "__main__":
    main()
