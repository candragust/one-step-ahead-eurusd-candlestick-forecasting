"""Build the journal baseline predictions without retraining any model."""

import csv
import hashlib
import json
from datetime import datetime
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from run_ablation_v1 import COMPONENTS, FOLDS, ROOT, SEGMENTS, SPLITS, verify_schedule


OUTPUT = ROOT / "results_jurnal_baselines_v1"
PIPS = 10_000
MODELS = ("persistence", "previous_close", "previous_close_wick", "arima_original", "arima_corrected")
MAE_TARGETS = (*COMPONENTS, "ohlc", "hlc")


def read_rows(path, fingerprints):
    fingerprints[path.relative_to(ROOT).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def values(row, prefix=""):
    candle = tuple(float(row[f"{prefix}{name}"]) for name in COMPONENTS)
    if not all(isfinite(value) and value > 0 for value in candle):
        raise ValueError(f"Invalid OHLC values: {candle}")
    return candle


def coherent(candle):
    opened, high, low, closed = candle
    return low <= min(opened, closed) <= max(opened, closed) <= high


def read_segments(timeframe, fold, fingerprints):
    root = SPLITS / timeframe / f"fold{fold:02d}"
    segments = {}
    last = None
    for name in SEGMENTS:
        segment = [(datetime.fromisoformat(row["datetime"]), values(row))
                   for row in read_rows(root / f"{name}.csv", fingerprints)]
        if not segment:
            raise ValueError(f"Empty {name}: {root}")
        for timestamp, candle in segment:
            if (last is not None and timestamp <= last) or not coherent(candle):
                raise ValueError(f"Invalid timestamp order or actual OHLC at {root}: {timestamp}")
            last = timestamp
        segments[name] = segment
    return segments


def build_fold(timeframe, fold, archived, fingerprints):
    segments = read_segments(timeframe, fold, fingerprints)
    train, val, test = (segments[name] for name in SEGMENTS)
    upper = mean(h - max(o, c) for _, (o, h, _, c) in train)
    lower = mean(min(o, c) - l for _, (o, _, l, c) in train)
    arima_path = ROOT / "Arima" / "result" / "tvt_v02" / f"{timeframe}_evaluation_last3" / f"fold{fold:02d}_preds.csv"
    arima = read_rows(arima_path, fingerprints)
    if len(arima) != len(test) or len(archived) != len(test):
        raise ValueError(f"Number of predictions differs from test: {timeframe} fold {fold}")

    rows = []
    # At the first target use the last validation candle; then roll forward with observed candles.
    for index, ((timestamp, actual), (origin, lag), saved, prior) in enumerate(
        zip(test, [val[-1], *test[:-1]], arima, archived), 1
    ):
        original = values(saved, "pred_")
        if (timestamp != datetime.fromisoformat(prior["timestamp"]) or int(prior["row_in_fold"]) != index
                or actual != values(prior, "true_") or original != values(prior, "arima_pred_")):
            raise ValueError(f"Archive alignment failed: {timeframe} fold {fold} at {timestamp}")
        # The raw ARIMA export stored actual values as float32; score on the split values instead.
        if any(not isclose(a, b, abs_tol=1e-7, rel_tol=0) for a, b in zip(values(saved, "true_"), actual)):
            raise ValueError(f"ARIMA actual values differ from split: {timeframe} fold {fold} at {timestamp}")
        close = lag[3]
        predictions = (lag, (close,) * 4, (close, close + upper, close - lower, close), original,
                       (original[0], max(original), min(original), original[3]))
        for model, prediction in zip(MODELS, predictions):
            valid = coherent(prediction)
            if model != "arima_original" and not valid:
                raise ValueError(f"Non-coherent baseline: {model} {timeframe} fold {fold} at {timestamp}")
            errors = [abs(pred - obs) * PIPS for pred, obs in zip(prediction, actual)]
            rows.append({
                "timeframe": timeframe, "fold": fold, "row_in_fold": index,
                "timestamp": prior["timestamp"], "origin_timestamp": origin.isoformat(sep=" "), "model": model,
                **{f"true_{key}": value for key, value in zip(COMPONENTS, actual)},
                **{f"pred_{key}": value for key, value in zip(COMPONENTS, prediction)},
                **dict(zip((f"abs_error_{name}_pips" for name in MAE_TARGETS),
                           [*errors, mean(errors), mean(errors[1:])])),
                "incoherent": int(not valid),
            })
    return rows, {"timeframe": timeframe, "fold": fold, "train_samples": len(train),
                  "train_end": train[-1][0].isoformat(sep=" "), "test_samples": len(test),
                  "upper_wick_pips": upper * PIPS, "lower_wick_pips": lower * PIPS}


def summarize(timeframe, rows, fold=None):
    for model in MODELS:
        group = [row for row in rows if row["model"] == model and (fold is None or row["fold"] == fold)]
        yield {"timeframe": timeframe, "fold": "pooled" if fold is None else fold, "model": model,
               "samples": len(group), **{f"mae_{name}_pips": mean(row[f"abs_error_{name}_pips"] for row in group)
                                        for name in MAE_TARGETS},
               "incoherent_candles": sum(row["incoherent"] for row in group)}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    verify_schedule()
    fingerprints = {}
    predictions, metrics, offsets = [], [], []
    for timeframe, expected in (("h4", 396), ("d1", 66)):
        archive = ROOT / "results" / "dm_test" / timeframe / f"dm_input_{timeframe}_fold19_21.csv"
        archived = read_rows(archive, fingerprints)
        times = [datetime.fromisoformat(row["timestamp"]) for row in archived]
        if (len(times) != expected or len(set(times)) != expected or times != sorted(times)
                or any(row["timeframe"] != timeframe or int(row["fold"]) not in FOLDS for row in archived)):
            raise ValueError(f"Unexpected evaluation archive: {archive}")
        rows = []
        for fold in FOLDS:
            fold_rows, offset = build_fold(timeframe, fold, [r for r in archived if int(r["fold"]) == fold], fingerprints)
            rows.extend(fold_rows)
            offsets.append(offset)
        predictions.extend(rows)
        metrics.extend(summarize(timeframe, rows))
        for fold in FOLDS:
            metrics.extend(summarize(timeframe, rows, fold))

    if OUTPUT.resolve() != OUTPUT:
        raise ValueError(f"Baseline output path resolves elsewhere: {OUTPUT}")
    with TemporaryDirectory(prefix=".jurnal_baselines-", dir=ROOT) as tmp:
        stage = Path(tmp)
        write_csv(stage / "baseline_predictions.csv", predictions)
        write_csv(stage / "baseline_metrics.csv", metrics)
        write_csv(stage / "wick_offsets_by_fold.csv", offsets)
        (stage / "manifest.json").write_text(json.dumps({
            "experiment": "jurnal_baselines_v1", "horizon": 1, "pip_factor": PIPS,
            "folds": FOLDS, "wick_estimation_segment": "train_core", "arima_refitted": False,
            "input_sha256": fingerprints,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "output_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(stage.iterdir())},
        }, indent=2) + "\n", encoding="utf-8")
        if OUTPUT.exists():
            for file in stage.iterdir():
                existing = OUTPUT / file.name
                if existing.resolve() != existing or not existing.is_file() or existing.read_bytes() != file.read_bytes():
                    raise FileExistsError(f"Preserving existing baseline output with different content: {existing}")
            print(f"Verified identical baseline outputs in {OUTPUT}")
        else:
            stage.rename(OUTPUT)
            print(f"Wrote baseline outputs to {OUTPUT}")
    print(f"{len(predictions)} prediction rows, {len(metrics)} metric rows, {len(offsets)} wick offsets")


if __name__ == "__main__":
    main()
