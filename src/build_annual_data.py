"""
Build an annual version of all_data.xlsx.

The output keeps the sheet name and the columns of the monthly workbook, without
the unused best_real_* columns. Each annual row is the last available monthly observation for that
calendar year, usually December and May for the partial 2026 row currently in
the workbook. The 5y and 10y return columns are replaced by total returns
computed from the monthly series (forward_returns.py).

Run from the repository root:
    python src/build_annual_data.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from forward_returns import add_forward_returns


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "all_data.xlsx"
DEFAULT_OUTPUT = ROOT / "all_data_annual.xlsx"
SHEET_NAME = "Raw Data"


def build_annual_data(input_path: Path, output_path: Path) -> pd.DataFrame:
    df = pd.read_excel(input_path, sheet_name=SHEET_NAME)
    required = {"Year", "Month"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.sort_values(["Year", "Month"]).drop(columns=["best_real_5y", "best_real_10y"], errors="ignore")
    df = add_forward_returns(df, horizons=(5, 10))
    annual = (
        df
        .groupby("Year", as_index=False, sort=True)
        .tail(1)
        .reset_index(drop=True)
    )

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        annual.to_excel(writer, sheet_name=SHEET_NAME, index=False)
        ws = writer.book[SHEET_NAME]
        ws.freeze_panes = "A2"
        for column_cells in ws.columns:
            header = str(column_cells[0].value)
            width = min(max(len(header) + 2, 12), 24)
            ws.column_dimensions[column_cells[0].column_letter].width = width

    return annual


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    annual = build_annual_data(args.input, args.output)
    first = f"{int(annual.iloc[0]['Year'])}-{int(annual.iloc[0]['Month']):02d}"
    last = f"{int(annual.iloc[-1]['Year'])}-{int(annual.iloc[-1]['Month']):02d}"
    print(
        f"Wrote {len(annual)} annual rows and {annual.shape[1]} columns to "
        f"{args.output} ({first} through {last})."
    )


if __name__ == "__main__":
    main()
