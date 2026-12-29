"""
Visualise the three-rule ensemble signals against historical data.

Four stacked panels (shared x-axis):
  1. SPX monthly price (log) + 10-month SMA — Faber signal shading
  2. Shiller CAPE (annual) + purged Q60 threshold line — CAPE rule shading
  3. lag1_cpi_yoy and lag1_unrate (annual) + purged Q20 thresholds — Macro shading

  Annual CAPE and Macro signals use the same purged five-year training windows as
  the bars in panel 4.

  4. BAA excess per OOS fold (bar) coloured by n_firing, with majority marker

Run from the repository root:
    python src/plot_ensemble_signals.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

from rule_data_utils import label_ends

ROOT = Path(__file__).resolve().parents[1]
MONTHLY_PATH = ROOT / "all_data.xlsx"
ANNUAL_PATH  = ROOT / "all_data_annual.xlsx"
DETAIL_PATH  = ROOT / "results" / "combined_signals_detail.csv"
OUTPUT_PATH  = ROOT / "results" / "ensemble_signals.png"

FABER_LOOKBACK   = 10
ROLLING_MIN_OBS  = 20
CAPE_QUANTILE    = 0.60
MACRO_QUANTILE   = 0.20

# Colours
C_FABER   = "#4e79a7"   # blue
C_MACRO   = "#59a14f"   # green
C_CAPE    = "#e15759"   # red
C_MAJORITY= "#f28e2b"   # orange
C_NONE    = "#bab0ac"   # grey


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    monthly = pd.read_excel(MONTHLY_PATH, sheet_name="Raw Data")
    dates = (
        pd.to_datetime({"year": monthly["Year"].astype(int),
                        "month": monthly["Month"].astype(int), "day": 1})
        + pd.offsets.MonthEnd(0)
    )
    monthly = monthly.assign(date=dates).set_index("date").sort_index()

    annual = pd.read_excel(ANNUAL_PATH, sheet_name="Raw Data")
    dates_a = (
        pd.to_datetime({"year": annual["Year"].astype(int),
                        "month": annual["Month"].astype(int), "day": 1})
        + pd.offsets.MonthEnd(0)
    )
    annual = annual.assign(date=dates_a).set_index("date").sort_index()

    detail = pd.read_csv(DETAIL_PATH, parse_dates=["date"])
    return monthly, annual, detail


def fold_quantile(series: pd.Series, q: float, min_obs: int) -> pd.Series:
    """Quantile of the purged training years: those whose 5y return ends before each date."""
    ends = label_ends(series.index, 5)
    thresholds = []
    for date in series.index:
        train = series[(ends < date).to_numpy()]
        thresholds.append(train.dropna().quantile(q) if len(train) >= min_obs else float("nan"))
    return pd.Series(thresholds, index=series.index)


def shade_periods(ax, dates: pd.DatetimeIndex, signal: pd.Series,
                  color: str, alpha: float = 0.18, label: str = "") -> None:
    """Shade x-axis regions where signal is True."""
    in_region = False
    start = None
    plotted_label = False
    for d, v in zip(dates, signal):
        if v and not in_region:
            start = d
            in_region = True
        elif not v and in_region:
            kw = {"label": label} if not plotted_label else {}
            ax.axvspan(start, d, color=color, alpha=alpha, linewidth=0, **kw)
            plotted_label = True
            in_region = False
    if in_region:
        kw = {"label": label} if not plotted_label else {}
        ax.axvspan(start, dates[-1], color=color, alpha=alpha, linewidth=0, **kw)


def build_annual_signal_series(annual: pd.DataFrame) -> pd.DataFrame:
    """
    Compute threshold lines and rule fire states for the full annual history,
    with the same purged 5y training windows as the evaluated folds.
    """
    lag_cpi   = annual["cpi_yoy"].shift(1)
    lag_unrate= annual["unrate"].shift(1)
    cape      = annual["cape"]

    thresh_cpi   = fold_quantile(lag_cpi,    MACRO_QUANTILE, ROLLING_MIN_OBS)
    thresh_unrate= fold_quantile(lag_unrate, MACRO_QUANTILE, ROLLING_MIN_OBS)
    thresh_cape  = fold_quantile(cape,        CAPE_QUANTILE,  ROLLING_MIN_OBS)

    macro_fires = (lag_cpi < thresh_cpi) & (lag_unrate < thresh_unrate)
    cape_fires  = (cape > thresh_cape)  & (lag_unrate < fold_quantile(lag_unrate, 0.40, ROLLING_MIN_OBS))

    return pd.DataFrame({
        "lag_cpi":      lag_cpi,
        "lag_unrate":   lag_unrate,
        "cape":         cape,
        "thresh_cpi":   thresh_cpi,
        "thresh_unrate":thresh_unrate,
        "thresh_cape":  thresh_cape,
        "macro_fires":  macro_fires.fillna(False),
        "cape_fires":   cape_fires.fillna(False),
    }, index=annual.index)


def main() -> None:
    monthly, annual, detail = load_data()

    # Monthly SPX + Faber SMA
    spx = monthly["spx"].dropna()
    sma = spx.rolling(FABER_LOOKBACK).mean()
    faber_monthly = (spx < sma).where(sma.notna(), False)

    # Annual signal series (full history)
    asig = build_annual_signal_series(annual)

    # OOS fold detail — use 5y horizon (longer series)
    d5 = detail[detail["horizon"] == "5y"].sort_values("date").copy()

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(4, 1, figsize=(15, 14), sharex=True,
                             gridspec_kw={"height_ratios": [3, 2, 2, 2]})
    fig.suptitle(
        "Three-Rule Ensemble: Regime Signals vs S&P 500 History",
        fontsize=14, fontweight="bold", y=0.98
    )

    plot_start = pd.Timestamp("1970-01-01")
    oos_start  = d5["date"].min()
    oos_end    = d5["date"].max()

    # ---- Panel 1: SPX price + Faber shading ---------------------------------
    ax1 = axes[0]
    spx_trim = spx[spx.index >= plot_start]
    sma_trim = sma[sma.index >= plot_start]

    ax1.semilogy(spx_trim.index, spx_trim.values, color="black", lw=1.2,
                 label="S&P 500")
    ax1.semilogy(sma_trim.index, sma_trim.values, color=C_FABER, lw=1.2,
                 ls="--", alpha=0.8, label="10m SMA")

    # Shade Faber fires in monthly resolution
    shade_periods(ax1, faber_monthly.index[faber_monthly.index >= plot_start],
                  faber_monthly[faber_monthly.index >= plot_start],
                  C_FABER, alpha=0.15, label="Rule 1 fires (Faber)")

    ax1.set_ylabel("S&P 500 (log)", fontsize=9)
    ax1.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax1.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.legend(loc="upper left", fontsize=8, ncol=3)
    ax1.set_title("Rule 1 — Faber: SPX below 10-month SMA", fontsize=9,
                  loc="left", color=C_FABER)

    # ---- Panel 2: CAPE + threshold ------------------------------------------
    ax2 = axes[1]
    asig_trim = asig[asig.index >= plot_start]

    ax2.plot(asig_trim.index, asig_trim["cape"], color=C_CAPE, lw=1.5,
             label="CAPE")
    ax2.plot(asig_trim.index, asig_trim["thresh_cape"], color=C_CAPE, lw=1,
             ls="--", alpha=0.7, label=f"Purged Q{int(CAPE_QUANTILE*100)} threshold")
    shade_periods(ax2, asig_trim.index, asig_trim["cape_fires"],
                  C_CAPE, alpha=0.18, label="Rule 3 fires (CAPE)")

    ax2.set_ylabel("Shiller CAPE", fontsize=9)
    ax2.legend(loc="upper left", fontsize=8, ncol=3)
    ax2.set_title(
        "Rule 3 — CAPE: CAPE > Q60 AND lag Unemployment < Q40", fontsize=9,
        loc="left", color=C_CAPE
    )

    # ---- Panel 3: CPI + UNRATE + thresholds ---------------------------------
    ax3 = axes[2]
    ax3b = ax3.twinx()

    ax3.plot(asig_trim.index, asig_trim["lag_cpi"], color=C_MACRO, lw=1.5,
             label="lag CPI YoY (%)")
    ax3.plot(asig_trim.index, asig_trim["thresh_cpi"], color=C_MACRO, lw=1,
             ls="--", alpha=0.7, label=f"CPI Q{int(MACRO_QUANTILE*100)} threshold")

    ax3b.plot(asig_trim.index, asig_trim["lag_unrate"], color="#76b7b2", lw=1.5,
              label="lag Unemployment (%)")
    ax3b.plot(asig_trim.index, asig_trim["thresh_unrate"], color="#76b7b2",
              lw=1, ls="--", alpha=0.7,
              label=f"UNRATE Q{int(MACRO_QUANTILE*100)} threshold")

    shade_periods(ax3, asig_trim.index, asig_trim["macro_fires"],
                  C_MACRO, alpha=0.20, label="Rule 2 fires (Macro)")

    lines1, labs1 = ax3.get_legend_handles_labels()
    lines2, labs2 = ax3b.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labs1 + labs2, loc="upper right", fontsize=8, ncol=2)
    ax3.set_ylabel("CPI YoY (%)", fontsize=9)
    ax3b.set_ylabel("Unemployment (%)", fontsize=9, color="#76b7b2")
    ax3.set_title(
        "Rule 2 — Goldilocks: lag CPI < Q20 AND lag Unemployment < Q20",
        fontsize=9, loc="left", color=C_MACRO
    )

    # ---- Panel 4: BAA excess per OOS fold, coloured by n_firing -------------
    ax4 = axes[3]

    colour_map = {0: C_NONE, 1: C_FABER, 2: C_MAJORITY, 3: C_MAJORITY}
    bar_colours = [colour_map[n] for n in d5["n_firing"]]

    bars = ax4.bar(d5["date"], d5["baa_excess"], width=300,
                   color=bar_colours, edgecolor="white", linewidth=0.3)
    ax4.axhline(0, color="black", lw=0.8)
    ax4.axhline(1.0, color="grey", lw=0.7, ls=":", label="+1pp threshold")
    ax4.axhline(-1.0, color="grey", lw=0.7, ls=":")

    # Shade OOS window
    ax4.axvspan(oos_start - pd.Timedelta(days=180),
                oos_end   + pd.Timedelta(days=180),
                color="lightyellow", alpha=0.4, zorder=0, label="OOS window")

    ax4.set_ylabel("BAA − SPY (pp/yr)", fontsize=9)
    ax4.set_title(
        "BAA excess per OOS fold (5y horizon) — bar colour = rules firing",
        fontsize=9, loc="left"
    )

    legend_patches = [
        mpatches.Patch(color=C_NONE,     label="0 rules"),
        mpatches.Patch(color=C_FABER,    label="1 rule"),
        mpatches.Patch(color=C_MAJORITY, label="2–3 rules (Majority)"),
    ]
    ax4.legend(handles=legend_patches, loc="lower left", fontsize=8, ncol=3)

    # ---- Shared formatting --------------------------------------------------
    for ax in axes:
        ax.set_xlim(plot_start, pd.Timestamp("2026-12-31"))
        ax.grid(axis="y", color="lightgrey", lw=0.5, alpha=0.7)
        ax.tick_params(labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[-1].set_xlabel("Year", fontsize=9)
    fig.text(0.99, 0.002, "Annual CAPE and Macro signals use the same purged five-year training windows as the bars.",
             ha="right", fontsize=7, color="grey")
    fig.tight_layout(rect=[0, 0.01, 1, 0.97])

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    print(f"Saved: {OUTPUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()
