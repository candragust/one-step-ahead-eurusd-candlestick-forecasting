"""Regression tests for no-ensemble aggregation and the revision scenarios."""

import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import analyze_jurnal_v4 as analysis


class AnalysisTest(unittest.TestCase):
    def test_open_replacement_uses_c1_extrema(self):
        c1, c2 = analysis.adjustment((9.0, 1.3, 1.1, 1.2), 1.4)
        self.assertEqual(c1, (1.4, 1.3, 1.1, 1.2))
        self.assertEqual(c2, (1.4, 1.4, 1.1, 1.2))
        self.assertTrue(analysis.baseline.coherent(c2))

    def test_timestamp_drift_rejected(self):
        ts = datetime(2025, 7, 1)
        candle = (1.0, 1.2, 0.9, 1.1)
        row = {"fold": "19", "datetime": "2025-07-02"}
        row.update({f"true_{k}": v for k, v in zip(analysis.training.COMPONENTS, candle)})
        with self.assertRaisesRegex(ValueError, "timestamp mismatch"):
            analysis.combine([(19, 1, ts, ts - timedelta(days=1), candle, 30)], [row], "datetime")

    @patch.object(analysis.evaluation, "REPETITIONS", 40)
    def test_end_to_end_tables_separate_seeds_and_pair_losses(self):
        context, lag = [], []
        base = datetime(2025, 7, 1)
        for k in range(24):
            ts = base + timedelta(hours=k * 4)
            price = 1.18 + k * 0.0002
            context.append((19 + k // 8, k % 8 + 1, ts, ts - timedelta(hours=4),
                            (price, price + 0.002, price - 0.002, price + 0.001), 40))
            lag.append(price - 0.0002)
        fixed = {
            "persistence": tuple((x, x + 0.001, x - 0.001, x) for x in lag),
            "previous_close": tuple((x,) * 4 for x in lag),
            "previous_close_wick": tuple((x, x + 0.003, x - 0.003, x) for x in lag),
            "arima_original": tuple((x + 0.001, x + 0.0009, x - 0.001, x + 0.0011) for x in lag),
            "arima_corrected": tuple((x + 0.001, x + 0.0011, x - 0.001, x + 0.0011) for x in lag),
        }
        models = {model: {None: series} for model, series in fixed.items()}
        for j, model in enumerate(analysis.NEURAL, 1):
            models[model] = {
                seed: tuple(tuple(v + factor * j * 0.0001 * (1 + i % 3) for v in actual)
                            for i, (_, _, _, _, actual, _) in enumerate(context))
                for seed, factor in zip(analysis.training.SEEDS, (-2, -1, 0, 1, 2))
            }
        out = analysis.collect({"h4": context}, {"h4": tuple(lag)}, {"h4": models}, [], True)
        a = {row["model"]: row for row in out["tabel_a_mae"]}
        self.assertAlmostEqual(a["flf_lstm"]["hlc_mean"], 2.4)
        # Symmetric price errors would cancel under a price ensemble.
        self.assertGreater(a["flf_lstm"]["hlc_sd"], 0)
        self.assertIsNone(a["previous_close"]["hlc_sd"])
        self.assertEqual(len(out["tabel_c_ablasi"]), 6)
        b = out["tabel_b_dm_hln"]
        ablation = next(r for r in b if r["family"] == "ablation" and r["target"] == "hlc")
        self.assertEqual(ablation["samples"], 24)
        self.assertAlmostEqual(ablation["mean_difference_pips"], a["flf_lstm"]["hlc_mean"] - a["mse_lstm"]["hlc_mean"])
        self.assertTrue(0 <= ablation["p_holm"] <= 1)
        self.assertEqual(sum(r["family"] == "c2_exploratory" for r in b), 8)
        e = {r["model"]: r for r in out["tabel_e_skenario_open"]}
        self.assertEqual(e["arima_original"]["incoherent_candles_c2_mean"], 0)
        self.assertNotIn("arima_corrected", e)

    @patch.object(analysis.evaluation, "REPETITIONS", 40)
    def test_dm_positive_scaling_and_constant_differential(self):
        folds = [19] * 8 + [20] * 8 + [21] * 8
        loss = tuple(1 + i % 4 for i in range(24))
        zeros = (0,) * 24
        def test_case(values):
            return analysis.pairwise("h4", "primary", "ohlc", [("a", "b")],
                                     {"a": ((values,), ("a",)), "b": ((zeros,), ("b",))}, folds)[0]
        before, after = test_case(loss), test_case(tuple(0.75 * x for x in loss))
        self.assertAlmostEqual(before["dm_hln"], after["dm_hln"])
        self.assertAlmostEqual(before["p_holm"], after["p_holm"])
        self.assertAlmostEqual(0.75 * before["ci95_low"], after["ci95_low"])
        self.assertEqual(test_case((1,) * 24)["status"], "DM not estimable")
        self.assertEqual(test_case(zeros)["status"], "Identical losses")


if __name__ == "__main__":
    unittest.main()
