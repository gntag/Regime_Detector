"""Check the ensemble's portfolio arithmetic and that the chart shows the evaluated signals."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from combined_rules import portfolio_returns
from plot_ensemble_signals import DETAIL_PATH, build_annual_signal_series
from build_annual_data import add_forward_returns
from rule_data_utils import read_monthly_data


class EnsembleTest(unittest.TestCase):
    def test_mixed_portfolio_combines_wealth_and_not_annual_returns(self):
        stocks, bonds = np.array([10.0, 10.0, 10.0]), np.array([0.0, 0.0, 0.0])
        found = portfolio_returns(stocks, bonds, np.array([0.0, 1.0, 0.5]), years=5)
        self.assertAlmostEqual(found[0], 10.0)
        self.assertAlmostEqual(found[1], 0.0)
        self.assertAlmostEqual(found[2], (((1.1**5 + 1) / 2) ** 0.2 - 1) * 100)

    def test_chart_shows_the_signals_of_the_evaluated_folds(self):
        monthly = add_forward_returns(read_monthly_data(ROOT / "all_data.xlsx"), horizons=(5,))
        annual = monthly.groupby(monthly.index.year).tail(1)
        shown = build_annual_signal_series(annual)
        detail = pd.read_csv(DETAIL_PATH, parse_dates=["date"]).query("horizon == '5y'").set_index("date")
        self.assertEqual(len(detail), 34)
        for column in ("macro_fires", "cape_fires"):
            np.testing.assert_array_equal(shown.loc[detail.index, column], detail[column])


if __name__ == "__main__":
    unittest.main()
