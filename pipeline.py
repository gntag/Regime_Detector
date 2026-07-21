"""
Regime Detector - master pipeline.

Runs all rule-mining and validation steps in dependency order and writes all
results to results/ as CSV (and Excel for formatted reports).

Steps:
  1. build_annual_data      monthly -> annual snapshot          (< 1 s)
  2. monthly_rule_sweep     501,504 rules x 510-726 OOS folds  (~20-40 min)
  3. multiple_testing x3    White RC + Hansen SPA + Holm        (~5 min each)
  4. annual_rule_deep_dive  17,664 rules on annual data         (< 5 min)
  5. combined_rules         three-rule ensemble                 (< 1 min)
  6. faber_baseline         Faber TAA comparison                (< 1 min)
  7. plot_ensemble_signals  4-panel signal chart                [optional]
  8. plot_returns           allocation timeline + returns       [optional]

Usage:
    python pipeline.py                   # full pipeline
    python pipeline.py --skip-existing   # skip steps whose primary output exists
    python pipeline.py --fast            # skip monthly sweep + multiple testing
    python pipeline.py --no-plots        # skip visualization steps
    python pipeline.py --annual-only     # run only the annual deep-dive track
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
RESULTS = ROOT / "results"
PYTHON = sys.executable

# Block size per horizon (months): preserves autocorrelation from overlapping labels
_BLOCK_SIZE = {1: 12, 5: 60, 10: 120}


# ---------------------------------------------------------------------------
# Step runner
# ---------------------------------------------------------------------------

def run_step(
    label: str,
    cmd: list[str],
    *,
    skip_if: Path | None = None,
    force: bool = False,
) -> bool:
    """Execute one pipeline step.  Returns True if it ran, False if skipped."""
    if not force and skip_if is not None and skip_if.exists():
        print(f"  SKIP  {label}  ({skip_if.name} already exists)")
        return False

    print(f"\n{'=' * 72}")
    print(f"  RUN   {label}")
    print(f"{'=' * 72}")
    t0 = time.perf_counter()

    result = subprocess.run([PYTHON] + [str(c) for c in cmd], cwd=ROOT)
    elapsed = time.perf_counter() - t0

    if result.returncode != 0:
        print(f"\n  FAILED  {label}  (exit code {result.returncode})")
        sys.exit(result.returncode)

    print(f"\n  DONE   {label}  ({elapsed:.1f}s)")
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--skip-existing", action="store_true",
        help="Skip steps whose primary CSV output already exists in results/.",
    )
    p.add_argument(
        "--force", action="store_true",
        help="Re-run all steps regardless of existing outputs (overrides --skip-existing).",
    )
    p.add_argument(
        "--fast", action="store_true",
        help="Skip the monthly rule sweep and multiple-testing steps "
             "(assumes fold matrices already exist in results/).",
    )
    p.add_argument(
        "--annual-only", action="store_true",
        help="Run only the annual deep-dive track (skips monthly sweep).",
    )
    p.add_argument(
        "--no-plots", action="store_true",
        help="Skip visualization steps (plot_ensemble_signals, plot_returns).",
    )
    p.add_argument(
        "--horizons", nargs="+", type=int, default=[1, 5, 10],
        metavar="H", choices=[1, 5, 10],
        help="Return horizons in years for the monthly sweep (default: 1 5 10).",
    )
    p.add_argument(
        "--n-bootstrap", type=int, default=2000,
        help="Bootstrap draws for multiple-testing correction (default: 2000).",
    )
    p.add_argument(
        "--max-conditions", type=int, default=3, choices=[1, 2, 3],
        help="Maximum AND conditions per rule (default: 3).",
    )
    p.add_argument(
        "--min-switches", type=int, default=6,
        help="Minimum OOS switch count for a rule to qualify (default: 6).",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    force = args.force
    # --skip-existing activates skip logic; --force overrides it
    skip = args.skip_existing and not force

    RESULTS.mkdir(exist_ok=True)

    pipeline_start = time.perf_counter()
    print("\nRegime Detector — master pipeline")
    print(f"Results dir : {RESULTS}")
    print(f"Python      : {PYTHON}\n")

    # ------------------------------------------------------------------
    # Step 1: Build annual data
    # ------------------------------------------------------------------
    run_step(
        "1 · build_annual_data",
        [SRC / "build_annual_data.py"],
        skip_if=ROOT / "all_data_annual.xlsx" if skip else None,
        force=force,
    )

    # ------------------------------------------------------------------
    # Step 2: Monthly rule sweep (primary, slow)
    # ------------------------------------------------------------------
    if not args.fast and not args.annual_only:
        horizons_args = [str(h) for h in args.horizons]
        run_step(
            "2 · monthly_rule_sweep",
            [
                SRC / "monthly_rule_sweep.py",
                "--horizons", *horizons_args,
                "--save-fold-matrix",
                "--max-conditions", str(args.max_conditions),
                "--min-switches", str(args.min_switches),
            ],
            skip_if=RESULTS / "monthly_rule_sweep_top_rules.csv" if skip else None,
            force=force,
        )

    # ------------------------------------------------------------------
    # Steps 3a–3c: Multiple-testing correction (one per horizon)
    # ------------------------------------------------------------------
    if not args.fast and not args.annual_only:
        for h in args.horizons:
            matrix = RESULTS / f"monthly_fold_excess_matrix_{h}y.npz"
            if not matrix.exists():
                print(f"\n  WARN  fold matrix {matrix.name} not found — "
                      f"skipping multiple_testing {h}y")
                continue
            run_step(
                f"3 · multiple_testing ({h}y)",
                [
                    SRC / "multiple_testing.py",
                    "--years", str(h),
                    "--fold-matrix-path", matrix,
                    "--block-size", str(_BLOCK_SIZE[h]),
                    "--n-bootstrap", str(args.n_bootstrap),
                    "--label", "monthly",
                ],
                skip_if=RESULTS / f"multiple_testing_top_rules_monthly_{h}y.csv" if skip else None,
                force=force,
            )

    # ------------------------------------------------------------------
    # Step 4: Annual rule deep-dive
    # ------------------------------------------------------------------
    run_step(
        "4 · annual_rule_deep_dive",
        [SRC / "annual_rule_deep_dive.py", "--save-fold-matrix"],
        skip_if=RESULTS / "annual_rule_deep_dive_robust_rules.csv" if skip else None,
        force=force,
    )

    # ------------------------------------------------------------------
    # Step 5: Three-rule ensemble
    # ------------------------------------------------------------------
    run_step(
        "5 · combined_rules",
        [SRC / "combined_rules.py"],
        skip_if=RESULTS / "combined_signals_summary.csv" if skip else None,
        force=force,
    )

    # ------------------------------------------------------------------
    # Step 6: Faber baseline
    # ------------------------------------------------------------------
    run_step(
        "6 · faber_baseline",
        [SRC / "faber_baseline.py"],
        skip_if=RESULTS / "faber_monthly_metrics.csv" if skip else None,
        force=force,
    )

    # ------------------------------------------------------------------
    # Steps 7–8: Visualizations (optional)
    # ------------------------------------------------------------------
    if not args.no_plots:
        if (RESULTS / "combined_signals_detail.csv").exists():
            run_step(
                "7 · plot_ensemble_signals",
                [SRC / "plot_ensemble_signals.py"],
                skip_if=RESULTS / "ensemble_signals.png" if skip else None,
                force=force,
            )
        else:
            print("\n  SKIP  7 · plot_ensemble_signals  "
                  "(combined_signals_detail.csv not yet available)")

        run_step(
            "8 · plot_returns",
            [SRC / "plot_returns.py"],
            skip_if=RESULTS / "plot_returns.png" if skip else None,
            force=force,
        )

    # ------------------------------------------------------------------
    # Final status report
    # ------------------------------------------------------------------
    total = time.perf_counter() - pipeline_start
    print(f"\n{'=' * 72}")
    print(f"  PIPELINE COMPLETE  ({total / 60:.1f} min total)")
    print(f"{'=' * 72}")

    csvs = sorted(RESULTS.glob("*.csv"))
    if csvs:
        print(f"\nCSV outputs in {RESULTS.name}/  ({len(csvs)} files):")
        for f in csvs:
            size_kb = f.stat().st_size // 1024
            print(f"  {f.name:<58} {size_kb:>6} KB")

    print(f"\nAll results written to: {RESULTS}\n")


if __name__ == "__main__":
    main()
