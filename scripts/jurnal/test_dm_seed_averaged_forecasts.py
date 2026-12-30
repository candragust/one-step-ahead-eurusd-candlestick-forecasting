import unittest
from statistics import mean

from dm_seed_averaged_forecasts import average_prices, ensemble_mae, scores


class EnsembleTest(unittest.TestCase):
    def test_averages_components_before_absolute_loss(self):
        low = ((1.0, 1.25, 0.75, 1.0), (2.0, 2.25, 1.75, 2.0))
        high = ((1.5, 1.75, 1.25, 1.5), (2.5, 2.75, 2.25, 2.5))
        actual = ((1.25, 1.5, 1.0, 1.25), (2.25, 2.5, 2.0, 2.25))
        self.assertEqual(average_prices((low, high)), (actual,))
        ensemble = scores(actual, {"model": average_prices((low, high))})["model"]
        individual = scores(actual, {"model": (low, high)})["model"]
        self.assertEqual([row[4] for row in ensemble[0]], [0.0, 0.0])
        self.assertEqual(mean(row[4] for member in individual for row in member), 2500.0)

    def test_mae_keeps_scenarios_and_members_separate(self):
        actual = ((1.0, 1.25, 0.75, 1.0),)
        forecast = ((1.25, 1.25, 0.75, 1.0),)
        rows = list(ensemble_mae([("h4", (19,), actual, {"flf_lstm": (forecast,)},
                                   {"flf_lstm": (actual,)})]))
        self.assertEqual([(r["scenario"], r["ensemble_members"], r["mae_ohlc_pips"]) for r in rows],
                         [("A", 5, 625.0), ("C2", 5, 0.0)])


if __name__ == "__main__":
    unittest.main()
