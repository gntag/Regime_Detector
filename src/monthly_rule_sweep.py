"""
Monthly-frequency rule sweep.

Runs the same exhaustive rule search as annual_rule_deep_dive.py but on
monthly observations (~756 rows vs ~63 annual rows), giving substantially
more OOS folds and better statistical power.

Three forward-return horizons are supported:
  1y  — computed from monthly SPX price + CPI level (most independent folds)
  5y  — pre-computed columns already in all_data.xlsx
  10y — pre-computed columns already in all_data.xlsx

For the 1-year return, total bond return is approximated as:
  BAA total return ≈ coupon_yield + (-duration × Δyield)   [annual, nominal]
  Real return = nominal - realized CPI inflation over the same year

Durations used: BAA/AAA ≈ 7y, DGS10 ≈ 8y, DGS1 ≈ 1y.

Walk-forward purging:
  label_end(t) = t + H months
  Training set for test at t: all obs s where s < t AND s + H < t.
  Guarantees no label overlap between training and test.

  OOS folds by horizon (approx):
    1y  →  720+ folds  (12-month purge gap)
    5y  →  620+ folds  (60-month purge gap)
    10y →  490+ folds  (120-month purge gap)

Run from the repository root:
    python src/monthly_rule_sweep.py [--horizons 1 5 10]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rule_data_utils import (
    DEFAULT_OUTPUT_DIR,
    MIN_TRAIN_OBS,
    MONTHLY_ROLLING_WINDOW,
    SWITCH_THRESHOLD,
    CORE_FEATURES,
    MACRO_LAG_FEATURES,
    load_monthly_data,
    walk_forward_folds,
    write_excel,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MONTHLY_PATH = ROOT / "all_data.xlsx"

ALT_ASSETS = ["baa", "aaa", "dgs10", "dgs1"]
HIGH_QUANTILES = [0.60, 0.70, 0.80]
LOW_QUANTILES  = [0.20, 0.30, 0.40]
MIN_RANK_SWITCHES = 6      # higher threshold than annual because more folds exist

# Bond durations for 1y return approximation
DURATION = {"baa": 7.0, "aaa": 7.0, "dgs10": 8.0, "dgs1": 1.0}
DIV_YIELD = 0.02           # constant SPX dividend yield approximation


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def make_monthly_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Same 16 features as the annual sweep (8 core + 8 rolling deviation), but:
    - Macro variables lagged 1 month (instead of 1 year for annual data).
    - Rolling deviation window = 60 months (5-year equivalent).
    """
    missing = [c for c in CORE_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")

    parts = []
    for col in CORE_FEATURES:
        available = df[col].astype(float).shift(1) if col in MACRO_LAG_FEATURES else df[col].astype(float)
        fname = f"lag1_{col}" if col in MACRO_LAG_FEATURES else col
        prior_avg = available.shift(1).rolling(MONTHLY_ROLLING_WINDOW,
                                               min_periods=MONTHLY_ROLLING_WINDOW).mean()
        parts.append(available.rename(fname))
        parts.append((available - prior_avg).rename(f"{fname}_minus_prev5avg"))
    return pd.concat(parts, axis=1)


# ---------------------------------------------------------------------------
# Forward-return computation (1y only; 5y/10y already exist in the data)
# ---------------------------------------------------------------------------

def add_1y_forward_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append annualised real 1-year forward return columns for SPX and all
    alternative assets.  Column names: spx_real_1y, baa_real_1y, etc.

    Requires: spx, cpi (price level), baa, aaa, dgs10, dgs1 columns.
    """
    df = df.copy()
    required = {"spx", "cpi", "baa", "aaa", "dgs10", "dgs1"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Cannot compute 1y returns — missing columns: {missing}")

    # Realised 1-year inflation from CPI level
    inflation_1y = df["cpi"].shift(-12) / df["cpi"] - 1

    # SPX: price return + constant dividend yield, deflated by CPI
    spx_price_1y = df["spx"].shift(-12) / df["spx"] - 1
    df["spx_real_1y"] = ((spx_price_1y + DIV_YIELD) - inflation_1y) * 100

    # Bond assets: coupon - duration × yield change, deflated
    for asset in ALT_ASSETS:
        if asset not in df.columns:
            continue
        dur  = DURATION[asset]
        yield_col = df[asset] / 100
        coupon     = yield_col                                        # annual coupon
        price_chg  = -dur * (df[asset].shift(-12) - df[asset]) / 100 # capital gain
        nominal_1y = coupon + price_chg
        df[f"{asset}_real_1y"] = (nominal_1y - inflation_1y) * 100

    return df


# ---------------------------------------------------------------------------
# Rule structures (identical to annual_rule_deep_dive)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Condition:
    feature: str
    direction: str
    quantile: float

    @property
    def name(self) -> str:
        op = ">" if self.direction == "high" else "<"
        return f"{self.feature} {op} train_q{int(self.quantile * 100)}"


@dataclass(frozen=True)
class Rule:
    asset: str
    first: Condition
    second: Condition | None = None
    third: Condition | None = None

    @property
    def name(self) -> str:
        parts = [c.name for c in (self.first, self.second, self.third) if c is not None]
        return f"switch_to_{self.asset}_if_" + " AND ".join(parts)


def make_conditions(feature_names: list[str]) -> list[Condition]:
    conds = []
    for f in feature_names:
        for q in HIGH_QUANTILES:
            conds.append(Condition(f, "high", q))
        for q in LOW_QUANTILES:
            conds.append(Condition(f, "low", q))
    return conds


def condition_fires(cond: Condition, train_vals: pd.Series, test_val: float) -> bool:
    if pd.isna(test_val):
        return False
    threshold = train_vals.dropna().quantile(cond.quantile)
    if pd.isna(threshold):
        return False
    return test_val > threshold if cond.direction == "high" else test_val < threshold


# ---------------------------------------------------------------------------
# Vectorised horizon evaluation (same pattern as annual_rule_deep_dive)
# ---------------------------------------------------------------------------

def build_monthly_excess_matrix(
    monthly_df: pd.DataFrame,
    features: pd.DataFrame,
    years: int,
    max_conditions: int = 3,
    min_switches: int = 6,
) -> tuple[np.ndarray, list[str]]:
    """
    (n_rules, n_folds) fold-level excess matrix for the monthly sweep.
    Same structure as annual_rule_deep_dive.build_rule_excess_matrix.
    """
    spx_col = f"spx_real_{years}y" if years > 1 else "spx_real_1y"
    target_cols = [spx_col] + [
        (f"{a}_real_{years}y" if years > 1 else f"{a}_real_1y") for a in ALT_ASSETS
    ]
    available = [c for c in target_cols if c in monthly_df.columns]
    target = monthly_df[available].dropna().copy()
    target["label_end"] = target.index + pd.DateOffset(months=12 * years)
    X = features.reindex(target.index)

    folds = walk_forward_folds(X.index, target["label_end"], MIN_TRAIN_OBS)
    n_folds = len(folds)
    conditions = make_conditions(X.columns.tolist())
    test_positions = [ti[0] for _, ti, _ in folds]

    fires = np.zeros((n_folds, len(conditions)), dtype=bool)
    for fi, (train_idx, test_idx, _) in enumerate(folds):
        X_train = X.iloc[train_idx]
        x_test  = X.iloc[test_idx[0]]
        for ci, cond in enumerate(conditions):
            fires[fi, ci] = condition_fires(
                cond, X_train[cond.feature], x_test[cond.feature]
            )

    spx_ret = target.iloc[test_positions][spx_col].astype(float).to_numpy()
    asset_excess_arr = np.column_stack([
        target.iloc[test_positions][f"{a}_real_{years}y" if years > 1 else f"{a}_real_1y"]
        .astype(float).to_numpy() - spx_ret
        for a in ALT_ASSETS
        if (f"{a}_real_{years}y" if years > 1 else f"{a}_real_1y") in target.columns
    ])
    asset_list = [a for a in ALT_ASSETS
                  if (f"{a}_real_{years}y" if years > 1 else f"{a}_real_1y") in target.columns]
    asset_idx  = {a: i for i, a in enumerate(asset_list)}

    rule_names: list[str] = []
    excess_rows: list[np.ndarray] = []
    for asset in asset_list:
        ai = asset_idx[asset]
        exc_a = asset_excess_arr[:, ai]
        # 1-condition
        for ci, cond in enumerate(conditions):
            rf = fires[:, ci]
            if min_switches > 0 and rf.sum() < min_switches:
                continue
            excess_rows.append(np.where(rf, exc_a, 0.0))
            rule_names.append(Rule(asset, cond).name)
        # 2-condition (and optionally 3-condition nested inside)
        for fi2, first in enumerate(conditions):
            for si in range(fi2 + 1, len(conditions)):
                second = conditions[si]
                if first.feature == second.feature:
                    continue
                fires_12 = fires[:, fi2] & fires[:, si]
                if min_switches == 0 or fires_12.sum() >= min_switches:
                    excess_rows.append(np.where(fires_12, exc_a, 0.0))
                    rule_names.append(Rule(asset, first, second).name)
                if max_conditions >= 3:
                    for ui in range(si + 1, len(conditions)):
                        third = conditions[ui]
                        if third.feature == first.feature or third.feature == second.feature:
                            continue
                        fires_123 = fires_12 & fires[:, ui]
                        if min_switches > 0 and fires_123.sum() < min_switches:
                            continue
                        excess_rows.append(np.where(fires_123, exc_a, 0.0))
                        rule_names.append(Rule(asset, first, second, third).name)

    excess_matrix = np.vstack(excess_rows)
    print(f"Monthly {years}y: fold matrix {excess_matrix.shape[0]:,} rules x {n_folds} folds")
    return excess_matrix, rule_names


def evaluate_horizon_rules(
    monthly_df: pd.DataFrame,
    features: pd.DataFrame,
    years: int,
    max_conditions: int = 3,
) -> pd.DataFrame:
    spx_col   = f"spx_real_{years}y" if years > 1 else "spx_real_1y"
    target_cols = [spx_col] + [
        (f"{a}_real_{years}y" if years > 1 else f"{a}_real_1y") for a in ALT_ASSETS
    ]
    available = [c for c in target_cols if c in monthly_df.columns]
    if spx_col not in available:
        raise ValueError(f"Missing forward-return column: {spx_col}")

    target = monthly_df[available].dropna().copy()
    target["label_end"] = target.index + pd.DateOffset(months=12 * years)
    X = features.reindex(target.index)

    folds = walk_forward_folds(X.index, target["label_end"], MIN_TRAIN_OBS)
    n_folds = len(folds)
    conditions = make_conditions(X.columns.tolist())
    test_positions = [ti[0] for _, ti, _ in folds]

    # Build condition firing matrix (n_folds × n_conditions)
    fires = np.zeros((n_folds, len(conditions)), dtype=bool)
    for fi, (train_idx, test_idx, _) in enumerate(folds):
        X_train = X.iloc[train_idx]
        x_test  = X.iloc[test_idx[0]]
        for ci, cond in enumerate(conditions):
            fires[fi, ci] = condition_fires(
                cond, X_train[cond.feature], x_test[cond.feature]
            )

    spx_returns = target.iloc[test_positions][spx_col].astype(float).to_numpy()
    # Pre-compute per-asset excess arrays once (reused across all rules for that asset)
    asset_exc_cache: dict[str, np.ndarray] = {}
    for a in ALT_ASSETS:
        col = f"{a}_real_{years}y" if years > 1 else f"{a}_real_1y"
        if col in target.columns:
            asset_exc_cache[a] = target.iloc[test_positions][col].astype(float).to_numpy() - spx_returns
    rows: list[dict] = []

    def add_row(asset: str, first: Condition, second: Condition | None,
                third: Condition | None, rule_fires: np.ndarray) -> None:
        if asset not in asset_exc_cache:
            return
        asset_exc  = asset_exc_cache[asset]
        sel_exc    = np.where(rule_fires, asset_exc, 0.0)
        sw         = int(rule_fires.sum())
        n_conds    = 1 + (second is not None) + (third is not None)
        rows.append({
            "horizon":                   f"{years}y",
            "rule":                      Rule(asset, first, second, third).name,
            "asset":                     asset,
            "n_conditions":              n_conds,
            "condition_1":               first.name,
            "condition_2":               "" if second is None else second.name,
            "condition_3":               "" if third is None else third.name,
            "n_oos":                     n_folds,
            "switch_count":              sw,
            "switch_rate":               float(rule_fires.mean()),
            "mean_excess_vs_spx":        float(sel_exc.mean()),
            "precision_switch_beats_by_1": (
                float((asset_exc[rule_fires] > SWITCH_THRESHOLD).mean()) if sw else 0.0
            ),
            "beat_spx_by_1_rate":        float((sel_exc > SWITCH_THRESHOLD).mean()),
        })

    for asset in ALT_ASSETS:
        # 1-condition
        for ci, cond in enumerate(conditions):
            add_row(asset, cond, None, None, fires[:, ci])
        # 2-condition (and optionally 3-condition nested inside)
        for fi2, first in enumerate(conditions):
            for si in range(fi2 + 1, len(conditions)):
                second = conditions[si]
                if first.feature == second.feature:
                    continue
                fires_12 = fires[:, fi2] & fires[:, si]
                add_row(asset, first, second, None, fires_12)
                if max_conditions >= 3:
                    for ui in range(si + 1, len(conditions)):
                        third = conditions[ui]
                        if third.feature == first.feature or third.feature == second.feature:
                            continue
                        add_row(asset, first, second, third, fires_12 & fires[:, ui])

    by_n = pd.DataFrame(rows).groupby("n_conditions").size().to_dict()
    print(f"Monthly {years}y: {len(rows):,} rules, {n_folds} folds  "
          + "  ".join(f"({n}c: {cnt:,})" for n, cnt in sorted(by_n.items())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Robust cross-horizon rules
# ---------------------------------------------------------------------------

def robust_rules(results: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    if len(horizons) < 2:
        return pd.DataFrame()
    viable = results[results["switch_count"] >= MIN_RANK_SWITCHES].copy()
    pivot = viable.pivot_table(
        index=["rule", "asset", "n_conditions", "condition_1", "condition_2", "condition_3"],
        columns="horizon",
        values=["mean_excess_vs_spx", "switch_count", "precision_switch_beats_by_1"],
        aggfunc="first",
    )
    pivot.columns = [f"{m}_{h}" for m, h in pivot.columns]
    pivot = pivot.reset_index()
    excess_cols = [f"mean_excess_vs_spx_{h}y" for h in horizons
                   if f"mean_excess_vs_spx_{h}y" in pivot.columns]
    if len(excess_cols) < 2:
        return pd.DataFrame()
    pivot = pivot.dropna(subset=excess_cols)
    pivot["min_excess"] = pivot[excess_cols].min(axis=1)
    pivot["avg_excess"] = pivot[excess_cols].mean(axis=1)
    return pivot.sort_values(["min_excess", "avg_excess"], ascending=False)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def write_excel_report(
    results: pd.DataFrame,
    robust: pd.DataFrame,
    horizons: list[int],
    output_dir: Path,
) -> None:
    summary_cols = ["rule", "asset", "n_conditions", "n_oos", "switch_count",
                    "mean_excess_vs_spx", "precision_switch_beats_by_1"]
    sheets: dict[str, pd.DataFrame] = {}
    for h in horizons:
        label = f"{h}y"
        sub = results[(results["horizon"] == label) & (results["switch_count"] >= MIN_RANK_SWITCHES)]
        top = (sub.sort_values(["mean_excess_vs_spx", "precision_switch_beats_by_1"], ascending=False)
                  .head(25)[summary_cols].round(4))
        sheets[f"Top {label}"] = top
    if not robust.empty:
        robust_cols = (
            ["rule", "asset", "min_excess", "avg_excess"]
            + [c for c in robust.columns if c.startswith("mean_excess_vs_spx_")]
            + [c for c in robust.columns if c.startswith("switch_count_")]
            + ["condition_1", "condition_2", "condition_3"]
        )
        sheets["Robust"] = robust.head(30)[[c for c in robust_cols if c in robust.columns]].round(4)
    write_excel(output_dir / "monthly_rule_sweep_summary.xlsx", sheets)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--monthly-data", type=Path, default=DEFAULT_MONTHLY_PATH)
    p.add_argument("--output-dir",   type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument(
        "--horizons", nargs="+", type=int, default=[1, 5, 10],
        help="Forward-return horizons in years to evaluate (e.g. 1 5 10).",
    )
    p.add_argument(
        "--write-all-rules", action="store_true",
        help="Also write the full rule sweep CSV.",
    )
    p.add_argument(
        "--save-fold-matrix", action="store_true",
        help="Save per-rule, per-fold excess matrix .npz for multiple_testing.py.",
    )
    p.add_argument(
        "--max-conditions", type=int, default=3, choices=[1, 2, 3],
        help="Maximum number of AND conditions per rule (default: 3).",
    )
    p.add_argument(
        "--min-switches", type=int, default=6,
        help="Minimum switch count to include a rule in the fold matrix (default: 6).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading monthly data …")
    monthly_df = load_monthly_data(args.monthly_data)

    # Add 1y forward returns if requested
    if 1 in args.horizons:
        monthly_df = add_1y_forward_returns(monthly_df)

    print("Building monthly features (60-month rolling window) …")
    features = make_monthly_features(monthly_df)

    all_results: list[pd.DataFrame] = []
    for h in args.horizons:
        df_h = evaluate_horizon_rules(monthly_df, features, h, args.max_conditions)
        all_results.append(df_h)

    results = pd.concat(all_results, ignore_index=True)

    if args.write_all_rules:
        results.to_csv(args.output_dir / "monthly_rule_sweep_all_rules.csv", index=False)

    if args.save_fold_matrix:
        for h in args.horizons:
            em, rnames = build_monthly_excess_matrix(monthly_df, features, h, args.max_conditions, args.min_switches)
            np.savez_compressed(
                args.output_dir / f"monthly_fold_excess_matrix_{h}y.npz",
                excess_matrix=em,
                rule_names=np.array(rnames),
            )
            print(f"Saved monthly fold matrix {h}y to {args.output_dir}")

    # Top-rule CSV (viable only)
    viable = results[results["switch_count"] >= MIN_RANK_SWITCHES]
    top = (viable.sort_values(["horizon", "mean_excess_vs_spx"], ascending=[True, False])
                 .groupby("horizon").head(25))
    top.to_csv(args.output_dir / "monthly_rule_sweep_top_rules.csv", index=False)

    robust = robust_rules(results, args.horizons)
    if not robust.empty:
        robust.to_csv(args.output_dir / "monthly_rule_sweep_robust.csv", index=False)

    write_excel_report(results, robust, args.horizons, args.output_dir)

    # Quick console summary
    for h in args.horizons:
        label = f"{h}y"
        sub = results[(results["horizon"] == label) & (results["switch_count"] >= MIN_RANK_SWITCHES)]
        print(f"\nMonthly top 5 rules — {label}:")
        print(
            sub.sort_values("mean_excess_vs_spx", ascending=False)
            .head(5)[["rule", "asset", "n_oos", "switch_count",
                       "mean_excess_vs_spx", "precision_switch_beats_by_1"]]
            .round(4)
            .to_string(index=False)
        )

    print(f"\nOutputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
