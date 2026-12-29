"""
Deep dive into transparent annual rules that try to beat SPY.

Each rule defaults to SPY and switches to one alternative asset when one or two
simple percentile conditions are true. Thresholds are recomputed inside each
walk-forward fold from the purged training window only.

This script is exploratory rule mining. The fold thresholds are leakage-safe,
but ranking many rules after seeing the results is still multiple testing.

Run from the repository root:
    python src/annual_rule_deep_dive.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rule_data_utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_OUTPUT_DIR,
    MIN_TRAIN_OBS,
    SWITCH_THRESHOLD,
    horizon_config,
    label_ends,
    load_annual_data,
    make_features,
    walk_forward_folds,
    write_excel,
)


ALT_ASSETS = ["baa", "aaa", "dgs10", "dgs1"]
HIGH_QUANTILES = [0.60, 0.70, 0.80]
LOW_QUANTILES = [0.20, 0.30, 0.40]
MIN_RANK_SWITCHES = 3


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

    @property
    def name(self) -> str:
        if self.second is None:
            return f"switch_to_{self.asset}_if_{self.first.name}"
        return f"switch_to_{self.asset}_if_{self.first.name} AND {self.second.name}"

    @property
    def n_conditions(self) -> int:
        return 1 if self.second is None else 2


def make_conditions(feature_names: list[str]) -> list[Condition]:
    conditions = []
    for feature in feature_names:
        for quantile in HIGH_QUANTILES:
            conditions.append(Condition(feature, "high", quantile))
        for quantile in LOW_QUANTILES:
            conditions.append(Condition(feature, "low", quantile))
    return conditions


def make_rules(feature_names: list[str]) -> list[Rule]:
    conditions = make_conditions(feature_names)
    rules: list[Rule] = []
    for asset in ALT_ASSETS:
        for condition in conditions:
            rules.append(Rule(asset, condition))

        for i, first in enumerate(conditions):
            for second in conditions[i + 1 :]:
                if first.feature == second.feature:
                    continue
                rules.append(Rule(asset, first, second))
    return rules


def condition_fires(condition: Condition, train_values: pd.Series, test_value: float) -> bool:
    if pd.isna(test_value):
        return False
    threshold = train_values.dropna().quantile(condition.quantile)
    if pd.isna(threshold):
        return False
    if condition.direction == "high":
        return bool(test_value > threshold)
    return bool(test_value < threshold)


def rule_fires(rule: Rule, X_train: pd.DataFrame, x_test: pd.Series) -> bool:
    first = condition_fires(rule.first, X_train[rule.first.feature], x_test[rule.first.feature])
    if not first:
        return False
    if rule.second is None:
        return True
    return condition_fires(rule.second, X_train[rule.second.feature], x_test[rule.second.feature])


def evaluate_rule(
    rule: Rule,
    X: pd.DataFrame,
    target_frame: pd.DataFrame,
    years: int,
) -> dict[str, object]:
    config = horizon_config(years)
    folds = walk_forward_folds(X.index, target_frame["label_end"], MIN_TRAIN_OBS)
    selected_returns = []
    spx_returns = []
    asset_returns = []
    selected_excess = []
    asset_excess = []
    switches = []
    selected_beats_by_1 = []

    asset_col = f"{rule.asset}_real_{years}y"
    for train_idx, test_idx, _ in folds:
        test_pos = test_idx[0]
        x_test = X.iloc[test_pos]
        row = target_frame.iloc[test_pos]
        does_switch = rule_fires(rule, X.iloc[train_idx], x_test)
        spx_return = float(row[config.spx_return_col])
        alt_return = float(row[asset_col])
        selected_return = alt_return if does_switch else spx_return

        switches.append(does_switch)
        selected_returns.append(selected_return)
        spx_returns.append(spx_return)
        asset_returns.append(alt_return)
        selected_excess.append(selected_return - spx_return)
        asset_excess.append(alt_return - spx_return)
        selected_beats_by_1.append(selected_return - spx_return > SWITCH_THRESHOLD)

    selected_excess_s = pd.Series(selected_excess, dtype=float)
    asset_excess_s = pd.Series(asset_excess, dtype=float)
    switches_s = pd.Series(switches, dtype=bool)
    actual_opportunities = asset_excess_s > SWITCH_THRESHOLD
    true_positive_switches = switches_s & actual_opportunities

    switch_count = int(switches_s.sum())
    return {
        "horizon": f"{years}y",
        "rule": rule.name,
        "asset": rule.asset,
        "n_conditions": rule.n_conditions,
        "condition_1": rule.first.name,
        "condition_2": "" if rule.second is None else rule.second.name,
        "n_oos": len(switches_s),
        "switch_count": switch_count,
        "switch_rate": float(switches_s.mean()) if len(switches_s) else np.nan,
        "mean_selected_return": float(np.mean(selected_returns)),
        "mean_spx_return": float(np.mean(spx_returns)),
        "mean_asset_return": float(np.mean(asset_returns)),
        "mean_excess_vs_spx": float(selected_excess_s.mean()),
        "median_excess_vs_spx": float(selected_excess_s.median()),
        "hit_rate_when_switching": (
            float((asset_excess_s[switches_s] > 0).mean()) if switch_count else 0.0
        ),
        "precision_switch_beats_by_1": (
            float((asset_excess_s[switches_s] > SWITCH_THRESHOLD).mean()) if switch_count else 0.0
        ),
        "recall_asset_opportunity": (
            float(true_positive_switches.sum() / actual_opportunities.sum())
            if int(actual_opportunities.sum())
            else 0.0
        ),
        "beat_spx_by_1_rate": float(pd.Series(selected_beats_by_1, dtype=bool).mean()),
    }


def evaluate_baselines(target_frame: pd.DataFrame, years: int) -> pd.DataFrame:
    config = horizon_config(years)
    folds = walk_forward_folds(target_frame.index, target_frame["label_end"], MIN_TRAIN_OBS)
    rows = []
    for asset in ["spx", *ALT_ASSETS]:
        selected = []
        spx = []
        for _, test_idx, _ in folds:
            row = target_frame.iloc[test_idx[0]]
            spx_return = float(row[config.spx_return_col])
            selected_return = spx_return if asset == "spx" else float(row[f"{asset}_real_{years}y"])
            selected.append(selected_return)
            spx.append(spx_return)
        excess = pd.Series(selected) - pd.Series(spx)
        rows.append(
            {
                "horizon": f"{years}y",
                "rule": f"always_{asset}",
                "asset": asset,
                "n_conditions": 0,
                "condition_1": "",
                "condition_2": "",
                "n_oos": len(selected),
                "switch_count": 0 if asset == "spx" else len(selected),
                "switch_rate": 0.0 if asset == "spx" else 1.0,
                "mean_selected_return": float(np.mean(selected)),
                "mean_spx_return": float(np.mean(spx)),
                "mean_asset_return": float(np.mean(selected)),
                "mean_excess_vs_spx": float(excess.mean()),
                "median_excess_vs_spx": float(excess.median()),
                "hit_rate_when_switching": float((excess > 0).mean()) if asset != "spx" else 0.0,
                "precision_switch_beats_by_1": (
                    float((excess > SWITCH_THRESHOLD).mean()) if asset != "spx" else 0.0
                ),
                "recall_asset_opportunity": 1.0 if asset != "spx" else 0.0,
                "beat_spx_by_1_rate": float((excess > SWITCH_THRESHOLD).mean()),
            }
        )
    return pd.DataFrame(rows)


def build_target_frame(annual_df: pd.DataFrame, years: int) -> pd.DataFrame:
    config = horizon_config(years)
    return_cols = [config.spx_return_col] + [f"{asset}_real_{years}y" for asset in ALT_ASSETS]
    target = annual_df[return_cols].dropna().copy()
    target["label_end"] = label_ends(target.index, years)
    return target


def evaluate_horizon_rules(
    annual_df: pd.DataFrame,
    features: pd.DataFrame,
    years: int,
) -> pd.DataFrame:
    target_frame = build_target_frame(annual_df, years)
    X = features.reindex(target_frame.index)
    conditions = make_conditions(X.columns.tolist())
    folds = walk_forward_folds(X.index, target_frame["label_end"], MIN_TRAIN_OBS)
    test_positions = [test_idx[0] for _, test_idx, _ in folds]

    fires = np.zeros((len(test_positions), len(conditions)), dtype=bool)
    for fold_pos, (train_idx, test_idx, _) in enumerate(folds):
        X_train = X.iloc[train_idx]
        x_test = X.iloc[test_idx[0]]
        for condition_pos, condition in enumerate(conditions):
            fires[fold_pos, condition_pos] = condition_fires(
                condition,
                X_train[condition.feature],
                x_test[condition.feature],
            )

    config = horizon_config(years)
    spx_returns = target_frame.iloc[test_positions][config.spx_return_col].astype(float).to_numpy()
    rows: list[dict[str, object]] = []

    def add_row(asset: str, first: Condition, second: Condition | None, switches: np.ndarray) -> None:
        asset_returns = target_frame.iloc[test_positions][f"{asset}_real_{years}y"].astype(float).to_numpy()
        asset_excess = asset_returns - spx_returns
        selected_excess = np.where(switches, asset_excess, 0.0)
        switch_count = int(switches.sum())
        opportunities = asset_excess > SWITCH_THRESHOLD
        true_positive = switches & opportunities
        rows.append(
            {
                "horizon": f"{years}y",
                "rule": Rule(asset, first, second).name,
                "asset": asset,
                "n_conditions": 1 if second is None else 2,
                "condition_1": first.name,
                "condition_2": "" if second is None else second.name,
                "n_oos": len(test_positions),
                "switch_count": switch_count,
                "switch_rate": float(switches.mean()),
                "mean_selected_return": float((spx_returns + selected_excess).mean()),
                "mean_spx_return": float(spx_returns.mean()),
                "mean_asset_return": float(asset_returns.mean()),
                "mean_excess_vs_spx": float(selected_excess.mean()),
                "median_excess_vs_spx": float(np.median(selected_excess)),
                "hit_rate_when_switching": (
                    float((asset_excess[switches] > 0).mean()) if switch_count else 0.0
                ),
                "precision_switch_beats_by_1": (
                    float((asset_excess[switches] > SWITCH_THRESHOLD).mean()) if switch_count else 0.0
                ),
                "recall_asset_opportunity": (
                    float(true_positive.sum() / opportunities.sum()) if int(opportunities.sum()) else 0.0
                ),
                "beat_spx_by_1_rate": float((selected_excess > SWITCH_THRESHOLD).mean()),
            }
        )

    for asset in ALT_ASSETS:
        for condition_pos, condition in enumerate(conditions):
            add_row(asset, condition, None, fires[:, condition_pos])

        for first_pos, first in enumerate(conditions):
            for second_pos in range(first_pos + 1, len(conditions)):
                second = conditions[second_pos]
                if first.feature == second.feature:
                    continue
                add_row(asset, first, second, fires[:, first_pos] & fires[:, second_pos])

    print(f"{years}y: evaluated {len(rows):,} rules")
    return pd.DataFrame(rows)


def run_deep_dive(data_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    annual_df = load_annual_data(data_path)
    features = make_features(annual_df)

    all_results = []
    baseline_rows = []
    for years in [5, 10]:
        target_frame = build_target_frame(annual_df, years)
        baseline_rows.append(evaluate_baselines(target_frame, years))
        all_results.append(evaluate_horizon_rules(annual_df, features, years))

    return pd.concat(all_results, ignore_index=True), pd.concat(baseline_rows, ignore_index=True)


def robust_cross_horizon_rules(results: pd.DataFrame) -> pd.DataFrame:
    viable = results[results["switch_count"] >= MIN_RANK_SWITCHES].copy()
    pivot = viable.pivot_table(
        index=["rule", "asset", "n_conditions", "condition_1", "condition_2"],
        columns="horizon",
        values=["mean_excess_vs_spx", "switch_count", "precision_switch_beats_by_1"],
        aggfunc="first",
    )
    pivot.columns = [f"{metric}_{horizon}" for metric, horizon in pivot.columns]
    pivot = pivot.reset_index()
    needed = ["mean_excess_vs_spx_5y", "mean_excess_vs_spx_10y"]
    pivot = pivot.dropna(subset=needed)
    pivot["min_excess"] = pivot[needed].min(axis=1)
    pivot["avg_excess"] = pivot[needed].mean(axis=1)
    return pivot.sort_values(["min_excess", "avg_excess"], ascending=False)


def write_excel_report(
    output_dir: Path,
    results: pd.DataFrame,
    baselines: pd.DataFrame,
    robust: pd.DataFrame,
) -> None:
    display_cols = [
        "rule", "asset", "switch_count", "mean_selected_return",
        "mean_spx_return", "mean_excess_vs_spx", "precision_switch_beats_by_1",
        "condition_1", "condition_2",
    ]
    robust_cols = [
        "rule", "asset", "min_excess", "avg_excess",
        "mean_excess_vs_spx_5y", "mean_excess_vs_spx_10y",
        "switch_count_5y", "switch_count_10y", "condition_1", "condition_2",
    ]
    sheets: dict[str, pd.DataFrame] = {"Baselines": baselines.round(4)}
    for horizon in ["5y", "10y"]:
        top = (
            results[
                (results["horizon"] == horizon)
                & (results["switch_count"] >= MIN_RANK_SWITCHES)
            ]
            .sort_values(["mean_excess_vs_spx", "precision_switch_beats_by_1"], ascending=False)
            .head(25)[display_cols]
            .round(4)
        )
        sheets[f"Top {horizon}"] = top
    if not robust.empty:
        sheets["Both Horizons"] = robust.head(30)[[c for c in robust_cols if c in robust.columns]].round(4)
    write_excel(output_dir / "annual_rule_deep_dive.xlsx", sheets)


def build_rule_excess_matrix(
    annual_df: pd.DataFrame,
    features: pd.DataFrame,
    years: int,
) -> tuple[np.ndarray, list[str]]:
    """
    Build the (n_rules × n_folds) excess-return matrix needed for multiple-testing
    corrections.  excess_matrix[j, i] = selected_excess of rule j in OOS fold i
    (positive when the rule fires AND the alt-asset beats SPX; 0 when it doesn't fire).

    Returns (excess_matrix, rule_names).
    """
    config = horizon_config(years)
    target_frame = build_target_frame(annual_df, years)
    X = features.reindex(target_frame.index)
    conditions = make_conditions(X.columns.tolist())
    folds = walk_forward_folds(X.index, target_frame["label_end"], MIN_TRAIN_OBS)
    n_folds = len(folds)
    test_positions = [test_idx[0] for _, test_idx, _ in folds]

    # --- condition firing matrix: (n_folds, n_conditions) ---
    fires = np.zeros((n_folds, len(conditions)), dtype=bool)
    for fold_pos, (train_idx, test_idx, _) in enumerate(folds):
        X_train = X.iloc[train_idx]
        x_test = X.iloc[test_idx[0]]
        for cond_pos, cond in enumerate(conditions):
            fires[fold_pos, cond_pos] = condition_fires(
                cond, X_train[cond.feature], x_test[cond.feature]
            )

    spx_returns = target_frame.iloc[test_positions][config.spx_return_col].astype(float).to_numpy()

    # Asset excess per fold for each alt asset: (n_folds, n_assets)
    asset_excess_arr = np.column_stack([
        target_frame.iloc[test_positions][f"{a}_real_{years}y"].astype(float).to_numpy() - spx_returns
        for a in ALT_ASSETS
    ])
    asset_idx = {a: i for i, a in enumerate(ALT_ASSETS)}

    rule_names: list[str] = []
    excess_rows: list[np.ndarray] = []

    for asset in ALT_ASSETS:
        ai = asset_idx[asset]
        # Single-condition rules
        for cond_pos, cond in enumerate(conditions):
            rule_fires = fires[:, cond_pos]
            excess_rows.append(np.where(rule_fires, asset_excess_arr[:, ai], 0.0))
            rule_names.append(Rule(asset, cond).name)
        # Two-condition rules
        for first_pos, first in enumerate(conditions):
            for second_pos in range(first_pos + 1, len(conditions)):
                second = conditions[second_pos]
                if first.feature == second.feature:
                    continue
                rule_fires = fires[:, first_pos] & fires[:, second_pos]
                excess_rows.append(np.where(rule_fires, asset_excess_arr[:, ai], 0.0))
                rule_names.append(Rule(asset, first, second).name)

    excess_matrix = np.vstack(excess_rows)   # (n_rules, n_folds)
    print(f"{years}y: fold matrix built — {excess_matrix.shape[0]:,} rules × {n_folds} folds")
    return excess_matrix, rule_names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--write-all-rules",
        action="store_true",
        help="Also write the full exploratory rule sweep CSV.",
    )
    parser.add_argument(
        "--save-fold-matrix",
        action="store_true",
        help="Save per-rule, per-fold excess matrix as .npz (needed by multiple_testing.py).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results, baselines = run_deep_dive(args.data)
    robust = robust_cross_horizon_rules(results)

    if args.write_all_rules:
        results.to_csv(args.output_dir / "annual_rule_deep_dive_all_rules.csv", index=False)
    if args.save_fold_matrix:
        annual_df_mt = load_annual_data(args.data)
        features_mt  = make_features(annual_df_mt)
        for years in [5, 10]:
            excess_matrix, rule_names = build_rule_excess_matrix(annual_df_mt, features_mt, years)
            np.savez_compressed(
                args.output_dir / f"fold_excess_matrix_{years}y.npz",
                excess_matrix=excess_matrix,
                rule_names=np.array(rule_names),
            )
            print(f"Saved fold matrix {years}y to {args.output_dir}/fold_excess_matrix_{years}y.npz")
    baselines.to_csv(args.output_dir / "annual_rule_deep_dive_baselines.csv", index=False)
    robust.to_csv(args.output_dir / "annual_rule_deep_dive_robust_rules.csv", index=False)
    write_excel_report(args.output_dir, results, baselines, robust)

    print("\nTop rules positive in both horizons:")
    print(
        robust[
            [
                "asset",
                "min_excess",
                "avg_excess",
                "mean_excess_vs_spx_5y",
                "mean_excess_vs_spx_10y",
                "condition_1",
                "condition_2",
            ]
        ]
        .head(15)
        .round(4)
        .to_string(index=False)
    )
    print(f"\nWrote rule deep dive outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
