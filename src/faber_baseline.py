"""
Faber (2007) Tactical Asset Allocation baseline.

Two evaluation modes are produced:

1. Monthly (native): 10-month SMA on SPX price. Hold SPY when price >
   SMA; otherwise hold the 1-year Treasury (DGS1). Total returns. Reports
   CAGR, annualised volatility, CAGR / volatility (column "sharpe"), max
   drawdown, and turnover.

2. Annual (framework-compatible): At each December observation, check
   whether SPX > 10-month SMA. Use the same purged walk-forward folds and
   5y / 10y real forward-return columns as the rule deep-dive, so the
   Faber signal can be compared directly against the mined rules.

Reference:
    Faber, Mebane T. "A Quantitative Approach to Tactical Asset
    Allocation." Journal of Wealth Management 9(4), 2007.

Run from the repository root:
    python src/faber_baseline.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from forward_returns import monthly_total_returns
from rule_data_utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_OUTPUT_DIR,
    MIN_TRAIN_OBS,
    SHEET_NAME,
    horizon_config,
    label_ends,
    load_annual_data,
    walk_forward_folds,
    write_excel,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MONTHLY_PATH = ROOT / "all_data.xlsx"

LOOKBACK = 10       # Faber's 10-month SMA
BOND_PROXY = "dgs1" # 1-year Treasury as the "bonds" leg; available from 1962
ALT_ASSETS = ["baa", "aaa", "dgs10", "dgs1"]


# ---------------------------------------------------------------------------
# Mode 1 — monthly native strategy
# ---------------------------------------------------------------------------

def load_monthly(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=SHEET_NAME)
    required = {"Year", "Month", "spx", BOND_PROXY}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    dates = (
        pd.to_datetime({"year": df["Year"].astype(int), "month": df["Month"].astype(int), "day": 1})
        + pd.offsets.MonthEnd(0)
    )
    return df.assign(date=dates).set_index("date").sort_index()


def monthly_strategy(monthly: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Faber signal and returns for each month.

    Signal is 1 (hold SPY) or 0 (hold DGS1). It is based on closing price
    at month-end t and applied to the return earned in month t+1, so there
    is no look-ahead.
    """
    sma = monthly["spx"].rolling(LOOKBACK).mean()
    # 1=equity, 0=bonds; NaN until SMA is defined
    signal = (monthly["spx"] > sma).where(sma.notna()).astype(float)

    returns = monthly_total_returns(monthly)
    spx_return, bond_return = returns["spx"], returns[BOND_PROXY]

    # Signal at t -> return in t+1
    signal_lag = signal.shift(1)
    strategy = signal_lag * spx_return + (1 - signal_lag) * bond_return

    return monthly.assign(
        sma=sma,
        signal=signal,
        signal_lag=signal_lag,
        spx_return=spx_return,
        bond_return=bond_return,
        strategy_return=strategy,
    )


def performance_metrics(returns: pd.Series, label: str, turnover: float | None = None) -> dict:
    r = returns.dropna()
    n = len(r)
    cagr = float((1 + r).prod() ** (12 / n) - 1) * 100
    vol = float(r.std() * np.sqrt(12)) * 100
    sharpe = (cagr / 100) / (vol / 100) if vol else np.nan

    cum = (1 + r).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    max_dd = float(dd.min()) * 100

    return {
        "strategy": label,
        "start": str(r.index[0].date()),
        "end": str(r.index[-1].date()),
        "n_months": n,
        "cagr_pct": round(cagr, 3),
        "vol_ann_pct": round(vol, 3),
        "sharpe": round(sharpe, 3),
        "max_dd_pct": round(max_dd, 3),
        "turnover_monthly": round(turnover, 3) if turnover is not None else np.nan,
    }


def run_monthly(monthly_path: Path, output_dir: Path) -> pd.DataFrame:
    monthly = load_monthly(monthly_path)
    result = monthly_strategy(monthly)
    valid = result.dropna(subset=["strategy_return", "spx_return"])

    turnover = float(valid["signal_lag"].diff().abs().mean())

    rows = [
        performance_metrics(valid["strategy_return"], f"Faber TAA (SPY / {BOND_PROXY.upper()})", turnover),
        performance_metrics(valid["spx_return"], "Buy-and-hold SPY", 0.0),
        performance_metrics(valid["bond_return"], f"Buy-and-hold {BOND_PROXY.upper()}", 0.0),
    ]
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(output_dir / "faber_monthly_metrics.csv", index=False)

    # Save full monthly signal series
    valid[["sma", "signal", "signal_lag", "spx_return", "bond_return", "strategy_return"]].to_csv(
        output_dir / "faber_monthly_signals.csv"
    )

    return metrics_df


# ---------------------------------------------------------------------------
# Mode 2 — annual walk-forward (framework-compatible)
# ---------------------------------------------------------------------------

def compute_annual_signal(annual_df: pd.DataFrame, monthly: pd.DataFrame) -> pd.Series:
    """
    For each annual (December) observation, return 1 if SPX is above its
    10-month SMA at that date, else 0. The SMA uses only data up to and
    including that month (no look-ahead — the SMA itself requires only
    past prices).
    """
    monthly_sma = monthly["spx"].rolling(LOOKBACK).mean()
    monthly_signal = (monthly["spx"] > monthly_sma).where(monthly_sma.notna()).astype(float)

    # Align to annual observation dates
    signals = {}
    for date in annual_df.index:
        # Use the SMA signal for that exact month-end
        if date in monthly_signal.index:
            signals[date] = monthly_signal[date]
        else:
            # Nearest available month-end
            idx = monthly_signal.index.get_indexer([date], method="nearest")[0]
            signals[date] = float(monthly_signal.iloc[idx]) if idx >= 0 else np.nan
    return pd.Series(signals, name="faber_signal")


def build_faber_target_frame(annual_df: pd.DataFrame, years: int) -> pd.DataFrame:
    config = horizon_config(years)
    cols = [config.spx_return_col] + [f"{a}_real_{years}y" for a in ALT_ASSETS]
    target = annual_df[cols].dropna().copy()
    target["label_end"] = label_ends(target.index, years)
    return target


def evaluate_faber_annual(
    annual_df: pd.DataFrame,
    monthly: pd.DataFrame,
    years: int,
    bond_leg: str,
) -> dict:
    """
    Evaluate the Faber timing rule in the same walk-forward framework as
    the rule deep-dive. `bond_leg` selects which alternative asset to hold
    when the signal says stay out of equities (e.g. "baa", "dgs10").
    """
    config = horizon_config(years)
    signal = compute_annual_signal(annual_df, monthly)

    target = build_faber_target_frame(annual_df, years)
    folds = walk_forward_folds(target.index, target["label_end"], MIN_TRAIN_OBS)

    selected_excess = []
    spx_returns = []
    switches = []

    asset_col = f"{bond_leg}_real_{years}y"

    for _, test_idx, _ in folds:
        test_date = target.index[test_idx[0]]
        row = target.iloc[test_idx[0]]
        spx_r = float(row[config.spx_return_col])
        bond_r = float(row[asset_col]) if asset_col in row.index else np.nan

        sig = signal.get(test_date, np.nan)
        does_switch = bool(sig == 0) if not np.isnan(sig) else False

        selected_r = bond_r if does_switch else spx_r
        selected_excess.append(selected_r - spx_r)
        spx_returns.append(spx_r)
        switches.append(does_switch)

    n = len(switches)
    switch_count = sum(switches)
    excess_s = pd.Series(selected_excess, dtype=float)

    return {
        "horizon": f"{years}y",
        "strategy": f"Faber TAA -> {bond_leg.upper()} when out",
        "bond_leg": bond_leg,
        "n_oos": n,
        "switch_count": switch_count,
        "switch_rate": round(switch_count / n, 4) if n else np.nan,
        "mean_excess_vs_spx": round(float(excess_s.mean()), 4),
        "median_excess_vs_spx": round(float(excess_s.median()), 4),
        "mean_spx_return": round(float(np.mean(spx_returns)), 4),
        "mean_selected_return": round(float(np.mean([s + e for s, e in zip(spx_returns, selected_excess)])), 4),
    }


def run_annual(annual_path: Path, monthly_path: Path, output_dir: Path) -> pd.DataFrame:
    annual_df = load_annual_data(annual_path)
    monthly = load_monthly(monthly_path)

    rows = []
    for years in [5, 10]:
        for bond in ALT_ASSETS:
            rows.append(evaluate_faber_annual(annual_df, monthly, years, bond))

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "faber_annual_comparison.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def print_report(monthly_metrics: pd.DataFrame, annual_comparison: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("FABER TAA BASELINE - MONTHLY NATIVE STRATEGY")
    print("=" * 70)
    print(monthly_metrics.to_string(index=False))

    print("\n" + "=" * 70)
    print("FABER TAA BASELINE - ANNUAL FRAMEWORK COMPARISON (vs rule sweep)")
    print("=" * 70)
    for horizon in ["5y", "10y"]:
        sub = annual_comparison[annual_comparison["horizon"] == horizon]
        print(f"\nHorizon: {horizon}")
        print(
            sub[["strategy", "n_oos", "switch_count", "mean_selected_return",
                 "mean_spx_return", "mean_excess_vs_spx"]].to_string(index=False)
        )


def write_excel_report(
    monthly_metrics: pd.DataFrame,
    annual_comparison: pd.DataFrame,
    output_dir: Path,
) -> None:
    annual_cols = ["strategy", "n_oos", "switch_count", "mean_selected_return",
                   "mean_spx_return", "mean_excess_vs_spx", "median_excess_vs_spx"]
    write_excel(output_dir / "faber_baseline.xlsx", {
        "Monthly Strategy": monthly_metrics.round(4),
        "Annual 5y":  annual_comparison[annual_comparison["horizon"] == "5y"][annual_cols].round(4),
        "Annual 10y": annual_comparison[annual_comparison["horizon"] == "10y"][annual_cols].round(4),
    })


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annual-data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--monthly-data", type=Path, default=DEFAULT_MONTHLY_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    monthly_metrics = run_monthly(args.monthly_data, args.output_dir)
    annual_comparison = run_annual(args.annual_data, args.monthly_data, args.output_dir)

    print_report(monthly_metrics, annual_comparison)
    write_excel_report(monthly_metrics, annual_comparison, args.output_dir)
    print(f"\nOutputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
