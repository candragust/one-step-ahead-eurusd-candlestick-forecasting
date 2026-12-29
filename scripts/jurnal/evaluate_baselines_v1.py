"""Evaluate verified journal baselines without generating forecasts or fitting models."""

import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime
from math import isclose
from pathlib import Path
from random import Random
from statistics import mean, quantiles
from tempfile import NamedTemporaryFile

from build_baselines_v1 import FOLDS, MODELS, OUTPUT, PIPS, read_segments, values


REPORT = OUTPUT / "evaluasi_v1"
REPETITIONS = 10_000
BOOTSTRAP_SEED = 20260715
BLOCK = {"h4": 7, "d1": 4}
EXPECTED = {"h4": 396, "d1": 66}
SHORT_LABELS = {
    "persistence": "Persistensi per komponen",
    "previous_close": "Close sebelumnya",
    "previous_close_wick": "Close sebelumnya + rerata sumbu",
    "arima_original": "ARIMA tanpa penyesuaian",
    "arima_corrected": "ARIMA dengan penyesuaian",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verified_inputs():
    manifest_path = OUTPUT / "manifest.json"
    if manifest_path.resolve() != manifest_path:
        raise ValueError(f"Unexpected manifest path: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in ("baseline_predictions.csv", "baseline_metrics.csv"):
        path = OUTPUT / name
        if sha(path) != manifest["output_sha256"][name]:
            raise ValueError(f"Baseline output checksum mismatch: {name}")
    return manifest


def test_context(timeframe, fold, manifest):
    hashes = {}
    segments = read_segments(timeframe, fold, hashes)
    for name, digest in hashes.items():
        if manifest["input_sha256"][name] != digest:
            raise ValueError(f"Split checksum mismatch: {name}")

    test = segments["test"]
    timeline = segments["train_core"] + segments["validation"] + test
    start = len(timeline) - len(test)
    if start < 13:
        raise ValueError("ATR12 needs 13 preceding candles")
    true_ranges = [max(high - low, abs(high - lag[3]), abs(low - lag[3])) * PIPS
                   for (_, lag), (_, (_, high, low, _)) in zip(timeline, timeline[1:])]
    # TR for candle j is at position j-1. The slice ends before the target candle.
    return [(timestamp, timeline[i - 1][0], actual, mean(true_ranges[i - 13:i - 1]))
            for i, (timestamp, actual) in enumerate(test, start)]


def body_sign(candle):
    return (candle[3] > candle[0]) - (candle[3] < candle[0])


def r_squared(actual, predicted):
    center = mean(actual)
    total = sum((obs - center) ** 2 for obs in actual)
    if total == 0:
        raise ValueError("R-squared is undefined for a constant target within a fold")
    return 1 - sum((obs - pred) ** 2 for obs, pred in zip(actual, predicted)) / total


def bootstrap_da(groups, block, seed):
    rng = Random(seed)
    total = sum(map(len, groups))
    blocks = []
    for hits in groups:
        q, r = divmod(len(hits), block)
        doubled = hits + hits
        full = [sum(doubled[i:i + block]) for i in range(len(hits))]
        tail = [sum(doubled[i:i + r]) for i in range(len(hits))]
        blocks.append((full, tail, q, r))
    replicates = []
    for _ in range(REPETITIONS):
        hits = sum(sum(rng.choices(full, k=q)) + (rng.choice(tail) if r else 0)
                   for full, tail, q, r in blocks)
        replicates.append(hits / total)
    percentiles = quantiles(replicates, n=40, method="inclusive")
    return percentiles[0], percentiles[-1]


def evaluate():
    manifest = verified_inputs()
    source = load_csv(OUTPUT / "baseline_predictions.csv")
    totals = load_csv(OUTPUT / "baseline_metrics.csv")
    groups = defaultdict(list)
    for row in source:
        groups[row["timeframe"], int(row["fold"]), row["model"]].append(row)
    if set(groups) != {(tf, fold, model) for tf in EXPECTED for fold in FOLDS for model in MODELS}:
        raise ValueError("Unexpected baseline prediction groups")

    output = []
    for timeframe, expected in EXPECTED.items():
        contexts = {fold: test_context(timeframe, fold, manifest) for fold in FOLDS}
        if sum(map(len, contexts.values())) != expected:
            raise ValueError(f"Unexpected total number of test candles: {timeframe}")
        atr = mean(atr for rows in contexts.values() for _, _, _, atr in rows)
        signs = [body_sign(actual) for rows in contexts.values() for _, _, actual, _ in rows]
        for model in MODELS:
            r2 = []
            abs_errors, range_errors, opening_gaps, fold_hits = [], [], [], []
            candles, nonflat = 0, 0
            for fold, context in contexts.items():
                rows = groups[timeframe, fold, model]
                if len(rows) != len(context):
                    raise ValueError(f"Test coverage mismatch: {timeframe} {fold} {model}")
                actuals, forecasts, hits = [], [], []
                for i, (row, (ts, origin, actual, _)) in enumerate(zip(rows, context), 1):
                    if (datetime.fromisoformat(row["timestamp"]) != ts or values(row, "true_") != actual
                            or datetime.fromisoformat(row["origin_timestamp"]) != origin or int(row["row_in_fold"]) != i):
                        raise ValueError(f"Baseline alignment mismatch: {timeframe} {fold} {model} {ts}")
                    pred = values(row, "pred_")
                    actuals.append(actual)
                    forecasts.append(pred)
                    sign = body_sign(pred)
                    hits.append(int(body_sign(actual) == sign))
                    nonflat += sign != 0
                    abs_errors.append(mean(abs(a - p) * PIPS for a, p in zip(actual, pred)))
                    range_errors.append(abs((pred[1] - pred[2]) - (actual[1] - actual[2])) * PIPS)
                    candles += int(row["incoherent"])
                    if model == "previous_close":
                        opening_gaps.append(abs(actual[0] - pred[0]) * PIPS)
                r2.append([r_squared([a[i] for a in actuals], [p[i] for p in forecasts]) for i in (1, 2, 3)])
                fold_hits.append(hits)

            metrics, = (row for row in totals if row["timeframe"] == timeframe
                        and row["fold"] == "pooled" and row["model"] == model)
            mae = mean(abs_errors)
            if (not isclose(mae, float(metrics["mae_ohlc_pips"])) or int(metrics["samples"]) != expected
                    or candles != int(metrics["incoherent_candles"])):
                raise ValueError(f"Baseline summary mismatch: {timeframe} {model}")
            ci = bootstrap_da(fold_hits, BLOCK[timeframe], BOOTSTRAP_SEED) if nonflat else (None, None)
            output.append({
                "timeframe": timeframe, "model": model, "samples": expected,
                **{f"mae_{component}_pips": float(metrics[f"mae_{component}_pips"])
                   for component in ("open", "high", "low", "close", "ohlc", "hlc")},
                "opening_gap_mae_pips": mean(opening_gaps) if opening_gaps else None,
                **{f"r2_{key}_mean_fold": mean(x[i] for x in r2) for i, key in enumerate(("high", "low", "close"))},
                "r2_hlc_mean_fold": mean(mean(x) for x in r2), "body_da": sum(map(sum, fold_hits)) / expected,
                "body_da_ci95_low": ci[0], "body_da_ci95_high": ci[1], "always_flat": not nonflat,
                "actual_up": signs.count(1), "actual_down": signs.count(-1), "actual_flat": signs.count(0),
                "atr12_lagged_mean_pips": atr, "mae_ohlc_over_atr12": mae / atr,
                "range_mae_pips": mean(range_errors), "incoherent_candles": candles,
            })
    return output


def write_metrics(rows):
    if REPORT.resolve() != REPORT:
        raise ValueError(f"Unexpected report directory: {REPORT}")
    REPORT.mkdir(exist_ok=True)
    path = REPORT / "metrik_evaluasi_baseline.csv"
    if path.resolve() != path:
        raise ValueError(f"Unexpected output path: {path}")
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=REPORT, delete=False) as tmp:
        writer = csv.DictWriter(tmp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    staged = Path(tmp.name)
    try:
        if not path.exists():
            staged.rename(path)
        elif path.read_bytes() != staged.read_bytes():
            raise FileExistsError(f"Preserving different output: {path}")
    finally:
        staged.unlink(missing_ok=True)
    return path


def main():
    rows = evaluate()
    path = write_metrics(rows)
    print(f"Verified and scored {len(rows)} timeframe/model rows: {path}")


if __name__ == "__main__":
    main()
