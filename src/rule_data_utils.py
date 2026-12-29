"""Shared data helpers for the annual SPY/BAA rule pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from forward_returns import add_forward_returns


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT / "all_data_annual.xlsx"
DEFAULT_OUTPUT_DIR = ROOT / "results"
SHEET_NAME = "Raw Data"

SWITCH_THRESHOLD = 1.0
ROLLING_AVG_YEARS = 5
MONTHLY_ROLLING_WINDOW = 60   # 5-year window in months
MIN_TRAIN_OBS = 20

CORE_FEATURES = [
    "cape",
    "cpi_yoy",
    "slope_10y1y",
    "aaa_baa_spread",
    "dgs10",
    "fedfunds",
    "unrate",
    "baa",
]
MACRO_LAG_FEATURES = {"cpi_yoy", "fedfunds", "unrate"}


@dataclass(frozen=True)
class HorizonConfig:
    years: int
    spx_return_col: str
    baa_return_col: str
    target_col: str


def horizon_config(years: int) -> HorizonConfig:
    suffix = f"{years}y"
    return HorizonConfig(
        years=years,
        spx_return_col=f"spx_real_{suffix}",
        baa_return_col=f"baa_real_{suffix}",
        target_col=f"baa_beats_spx_by_1pct_{suffix}",
    )


def load_annual_data(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=SHEET_NAME)
    missing = {"Year", "Month"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required date columns: {sorted(missing)}")

    dates = pd.to_datetime(
        {
            "year": df["Year"].astype(int),
            "month": df["Month"].astype(int),
            "day": 1,
        }
    ) + pd.offsets.MonthEnd(0)
    return df.assign(date=dates).set_index("date").sort_index()


def make_features(df: pd.DataFrame, rolling_window: int = ROLLING_AVG_YEARS) -> pd.DataFrame:
    missing = [col for col in CORE_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    feature_parts = []
    for col in CORE_FEATURES:
        available = df[col].astype(float).shift(1) if col in MACRO_LAG_FEATURES else df[col].astype(float)
        feature_name = f"lag1_{col}" if col in MACRO_LAG_FEATURES else col
        prior_avg = available.shift(1).rolling(
            rolling_window,
            min_periods=rolling_window,
        ).mean()
        feature_parts.append(available.rename(feature_name))
        feature_parts.append((available - prior_avg).rename(f"{feature_name}_minus_prev5avg"))
    return pd.concat(feature_parts, axis=1)


def read_monthly_data(path: Path) -> pd.DataFrame:
    """Read the monthly workbook as it is, with a month-end DatetimeIndex."""
    df = pd.read_excel(path, sheet_name=SHEET_NAME)
    missing = {"Year", "Month"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing required date columns: {sorted(missing)}")
    dates = (
        pd.to_datetime({"year": df["Year"].astype(int), "month": df["Month"].astype(int), "day": 1})
        + pd.offsets.MonthEnd(0)
    )
    return df.assign(date=dates).set_index("date").sort_index()


def load_monthly_data(path: Path) -> pd.DataFrame:
    """Read the monthly workbook and compute 1y, 5y and 10y total forward returns."""
    return add_forward_returns(read_monthly_data(path))


def label_ends(index: pd.DatetimeIndex, years: int) -> pd.Series:
    """Month-end at which each forward return is complete (29 February in leap years)."""
    return pd.Series(index + pd.DateOffset(years=years) + pd.offsets.MonthEnd(0), index=index)


def walk_forward_folds(
    index: pd.DatetimeIndex,
    label_end: pd.Series,
    min_train_obs: int,
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    folds = []
    for test_date in index:
        train_mask = (index < test_date) & (label_end.loc[index] < test_date)
        train_idx = np.flatnonzero(train_mask.to_numpy())
        test_idx = np.flatnonzero(index == test_date)
        if len(train_idx) >= min_train_obs and len(test_idx) == 1:
            folds.append((train_idx, test_idx, str(test_date.year)))
    return folds


def write_excel(path: Path, sheets: dict[str, "pd.DataFrame"]) -> None:
    """Write named DataFrames to a multi-sheet Excel file with frozen headers and auto-width columns."""
    from openpyxl.styles import Font
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            if df is None or df.empty:
                continue
            df.to_excel(writer, sheet_name=name[:31], index=False)
            ws = writer.sheets[name[:31]]
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = Font(bold=True)
            for col_cells in ws.columns:
                width = max(len(str(c.value or "")) for c in col_cells)
                ws.column_dimensions[col_cells[0].column_letter].width = min(width + 2, 60)
    print(f"Wrote: {path}")
