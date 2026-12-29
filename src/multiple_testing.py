"""
Multiple-testing correction for the annual rule sweep.

Implements White's Reality Check (RC) and Hansen's Superior Predictive
Ability (SPA) test to determine whether the best-performing rule in the
17,664-rule sweep genuinely beats SPY or is a data-mining artefact.

Global test (RC / SPA)
  H0: No rule in the universe has positive expected excess return vs SPY.
  A low p-value means at least one rule is likely real.

Per-rule bootstrap p-values
  Individual H0: E[excess_j] <= 0.
  Reported with Holm step-down correction across the N rules tested.

Usage:
    # First generate the fold matrix (takes ~2 min):
    python src/annual_rule_deep_dive.py --save-fold-matrix

    # Then run this script:
    python src/multiple_testing.py [--years 5] [--n-bootstrap 2000]

Reference:
    White, H. (2000). "A Reality Check for Data Snooping." Econometrica.
    Hansen, P. R. (2005). "A Test for Superior Predictive Ability." JBES.

Run from the repository root.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rule_data_utils import (
    DEFAULT_DATA_PATH,
    DEFAULT_OUTPUT_DIR,
    load_annual_data,
    make_features,
    write_excel,
)
from annual_rule_deep_dive import build_rule_excess_matrix, build_target_frame

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Core bootstrap tests
# ---------------------------------------------------------------------------

def _resample_indices(n: int, block_size: int, rng: np.random.Generator) -> np.ndarray:
    """Circular block bootstrap indices of length n with blocks of size block_size."""
    if block_size <= 1:
        return rng.integers(0, n, size=n)
    n_blocks = int(np.ceil(n / block_size))
    starts = rng.integers(0, n, size=n_blocks)
    idx = np.concatenate([np.arange(s, s + block_size) % n for s in starts])
    return idx[:n]


def white_reality_check(
    excess_matrix: np.ndarray,
    n_bootstrap: int = 2000,
    block_size: int = 1,
    rng_seed: int = 42,
    chunk_size: int = 5000,
) -> dict:
    """
    White (2000) Reality Check global test.

    excess_matrix: (n_rules, n_folds) array.  excess_matrix[j,i] is the
    per-fold excess return (vs SPX) of rule j in OOS fold i.

    Uses chunked BLAS so the (n_rules × n_bootstrap) output matrix is never
    fully materialised — only a running max per bootstrap draw is kept.
    """
    n_rules, n_folds = excess_matrix.shape
    rng = np.random.default_rng(rng_seed)

    rule_means = excess_matrix.mean(axis=1)          # (n_rules,)
    T_n = float(np.sqrt(n_folds) * rule_means.max())

    weights = np.zeros((n_folds, n_bootstrap), dtype=np.float32)
    for b in range(n_bootstrap):
        idx = _resample_indices(n_folds, block_size, rng)
        np.add.at(weights[:, b], idx, 1.0 / n_folds)

    scale = float(np.sqrt(n_folds))
    T_boot = np.full(n_bootstrap, -np.inf, dtype=np.float64)
    for lo in range(0, n_rules, chunk_size):
        chunk = excess_matrix[lo: lo + chunk_size].astype(np.float32)
        means_c = rule_means[lo: lo + chunk_size].astype(np.float32)
        boot_c = chunk @ weights                          # (chunk, n_bootstrap)
        T_boot = np.maximum(T_boot, scale * (boot_c - means_c[:, np.newaxis]).max(axis=0))

    p_rc = float((T_boot >= T_n).mean())
    return {
        "test": "White RC",
        "n_rules": n_rules,
        "n_folds": n_folds,
        "n_bootstrap": n_bootstrap,
        "block_size": block_size,
        "test_statistic": round(T_n, 6),
        "p_value": round(p_rc, 4),
        "best_mean_excess": round(float(rule_means.max()), 4),
        "best_rule_idx": int(rule_means.argmax()),
    }


def hansen_spa(
    excess_matrix: np.ndarray,
    n_bootstrap: int = 2000,
    block_size: int = 1,
    rng_seed: int = 43,
    chunk_size: int = 5000,
) -> dict:
    """
    Hansen (2005) SPA test, lower-bound version without studentisation.

    Like RC, but rules with a negative sample mean are not recentred. Of
    Hansen's three versions this one gives the smallest p-value.
    """
    n_rules, n_folds = excess_matrix.shape
    rng = np.random.default_rng(rng_seed)

    rule_means = excess_matrix.mean(axis=1)
    T_n = float(np.sqrt(n_folds) * rule_means.max())
    centering = np.where(rule_means >= 0, rule_means, 0.0).astype(np.float32)

    weights = np.zeros((n_folds, n_bootstrap), dtype=np.float32)
    for b in range(n_bootstrap):
        idx = _resample_indices(n_folds, block_size, rng)
        np.add.at(weights[:, b], idx, 1.0 / n_folds)

    scale = float(np.sqrt(n_folds))
    T_boot = np.full(n_bootstrap, -np.inf, dtype=np.float64)
    for lo in range(0, n_rules, chunk_size):
        chunk = excess_matrix[lo: lo + chunk_size].astype(np.float32)
        ctr_c  = centering[lo: lo + chunk_size]
        boot_c = chunk @ weights                          # (chunk, n_bootstrap)
        T_boot = np.maximum(T_boot, scale * (boot_c - ctr_c[:, np.newaxis]).max(axis=0))

    p_spa = float((T_boot >= T_n).mean())
    return {
        "test": "Hansen SPA",
        "n_rules": n_rules,
        "n_folds": n_folds,
        "n_bootstrap": n_bootstrap,
        "block_size": block_size,
        "test_statistic": round(T_n, 6),
        "p_value": round(p_spa, 4),
        "best_mean_excess": round(float(rule_means.max()), 4),
        "best_rule_idx": int(rule_means.argmax()),
    }


def per_rule_bootstrap_pvalues(
    excess_matrix: np.ndarray,
    n_bootstrap: int = 2000,
    block_size: int = 1,
    rng_seed: int = 44,
    chunk_size: int = 5000,
) -> np.ndarray:
    """
    Individual bootstrap p-values for each rule: H0: E[excess_j] <= 0.

    Imposes H0 by centering each rule's data at zero before resampling.
    Chunked BLAS: processes rules in batches so the full (n_rules × n_bootstrap)
    matrix is never in memory simultaneously.  Returns shape (n_rules,).
    """
    n_rules, n_folds = excess_matrix.shape
    rng = np.random.default_rng(rng_seed)
    rule_means = excess_matrix.mean(axis=1)

    weights = np.zeros((n_folds, n_bootstrap), dtype=np.float32)
    for b in range(n_bootstrap):
        idx = _resample_indices(n_folds, block_size, rng)
        np.add.at(weights[:, b], idx, 1.0 / n_folds)

    exceed = np.zeros(n_rules, dtype=np.int32)
    for lo in range(0, n_rules, chunk_size):
        chunk = excess_matrix[lo: lo + chunk_size].astype(np.float32)
        means_c = rule_means[lo: lo + chunk_size].astype(np.float32)
        centered_c = chunk - means_c[:, np.newaxis]       # impose H0
        boot_c = centered_c @ weights                     # (chunk, n_bootstrap)
        exceed[lo: lo + chunk_size] = (boot_c >= means_c[:, np.newaxis]).sum(axis=1)

    return exceed.astype(float) / n_bootstrap


def holm_correction(pvalues: np.ndarray) -> np.ndarray:
    """Holm (1979) step-down correction; returns adjusted p-values."""
    n = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(n)
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        adj = float((n - rank) * pvalues[orig_idx])
        running_max = max(running_max, adj)
        adjusted[orig_idx] = min(running_max, 1.0)
    return adjusted


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def write_excel_report(
    rc_result: dict,
    spa_result: dict,
    top_rules_df: pd.DataFrame,
    output_dir: Path,
    suffix: str,
) -> None:
    global_tests = pd.DataFrame([
        {
            "test":             rc_result["test"],
            "n_rules":          rc_result["n_rules"],
            "n_folds":          rc_result["n_folds"],
            "n_bootstrap":      rc_result["n_bootstrap"],
            "block_size":       rc_result["block_size"],
            "test_statistic":   rc_result["test_statistic"],
            "p_value":          rc_result["p_value"],
            "best_mean_excess": rc_result["best_mean_excess"],
        },
        {
            "test":             spa_result["test"],
            "n_rules":          spa_result["n_rules"],
            "n_folds":          spa_result["n_folds"],
            "n_bootstrap":      spa_result["n_bootstrap"],
            "block_size":       spa_result["block_size"],
            "test_statistic":   spa_result["test_statistic"],
            "p_value":          spa_result["p_value"],
            "best_mean_excess": spa_result["best_mean_excess"],
        },
    ])
    write_excel(output_dir / f"multiple_testing_{suffix}.xlsx", {
        "Global Tests": global_tests,
        "Top Rules":    top_rules_df,
    })


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--years", type=int, choices=[1, 5, 10], default=5)
    p.add_argument("--n-bootstrap", type=int, default=2000)
    p.add_argument("--block-size", type=int, default=1,
                   help="Block size for circular block bootstrap (1 = i.i.d.).")
    p.add_argument("--top-n", type=int, default=30,
                   help="Number of top rules to include in the report.")
    p.add_argument(
        "--fold-matrix-path", type=Path, default=None,
        help="Direct path to a .npz fold matrix (skips cache lookup). "
             "Useful for monthly matrices produced by monthly_rule_sweep.py.",
    )
    p.add_argument("--label", type=str, default="",
                   help="Label suffix for output files (e.g. 'monthly').")
    p.add_argument("--chunk-size", type=int, default=5000,
                   help="Rules per BLAS chunk for large matrices (default 5000).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Resolve fold matrix path
    if args.fold_matrix_path is not None:
        matrix_path = args.fold_matrix_path
    else:
        matrix_path = args.output_dir / f"fold_excess_matrix_{args.years}y.npz"
        if not matrix_path.exists():
            # Try monthly prefix too
            monthly_path = args.output_dir / f"monthly_fold_excess_matrix_{args.years}y.npz"
            if monthly_path.exists():
                matrix_path = monthly_path

    if matrix_path.exists():
        print(f"Loading fold matrix from {matrix_path}")
        data = np.load(matrix_path, allow_pickle=True)
        excess_matrix = data["excess_matrix"]
        rule_names: list[str] = list(data["rule_names"])
    else:
        print("Fold matrix not found — computing from annual data (~2 min) ...")
        print("Tip: run `python src/annual_rule_deep_dive.py --save-fold-matrix` to cache it.")
        annual_df = load_annual_data(args.data)
        features = make_features(annual_df)
        excess_matrix, rule_names = build_rule_excess_matrix(annual_df, features, args.years)
        np.savez_compressed(
            matrix_path,
            excess_matrix=excess_matrix,
            rule_names=np.array(rule_names),
        )
        print(f"Cached fold matrix to {matrix_path}")

    print(f"\nRunning White's Reality Check ({args.n_bootstrap:,} bootstrap iterations) …")
    rc = white_reality_check(excess_matrix, args.n_bootstrap, args.block_size, chunk_size=args.chunk_size)
    spa = hansen_spa(excess_matrix, args.n_bootstrap, args.block_size, chunk_size=args.chunk_size)

    print(f"\n{'='*60}")
    print(f"White RC  p-value: {rc['p_value']:.4f}   (best excess: {rc['best_mean_excess']:.4f} pp/yr)")
    print(f"Hansen SPA p-value: {spa['p_value']:.4f}")
    print(f"{'='*60}\n")

    print("Computing per-rule bootstrap p-values …")
    raw_pvals = per_rule_bootstrap_pvalues(excess_matrix, args.n_bootstrap, args.block_size, chunk_size=args.chunk_size)
    holm_pvals = holm_correction(raw_pvals)

    rule_means = excess_matrix.mean(axis=1)
    switch_counts = (excess_matrix != 0).sum(axis=1)

    # Build top-rules table
    top_idx = np.argsort(rule_means)[::-1][: args.top_n]
    top_df = pd.DataFrame({
        "rank": range(1, len(top_idx) + 1),
        "rule": [rule_names[i] for i in top_idx],
        "mean_excess": [round(float(rule_means[i]), 4) for i in top_idx],
        "switch_count": [int(switch_counts[i]) for i in top_idx],
        "p_raw": [round(float(raw_pvals[i]), 4) for i in top_idx],
        "p_holm": [round(float(holm_pvals[i]), 4) for i in top_idx],
    })

    suffix = f"{args.label}_{args.years}y" if args.label else f"{args.years}y"
    top_df.to_csv(args.output_dir / f"multiple_testing_top_rules_{suffix}.csv", index=False)

    pd.DataFrame([
        {k: v for k, v in rc.items() if k != "best_rule_idx"},
        {k: v for k, v in spa.items() if k != "best_rule_idx"},
    ]).to_csv(args.output_dir / f"multiple_testing_global_{suffix}.csv", index=False)

    write_excel_report(rc, spa, top_df, args.output_dir, suffix)

    print("Top rules after multiple-testing correction:")
    print(top_df.head(15).to_string(index=False))
    print(f"\nOutputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
