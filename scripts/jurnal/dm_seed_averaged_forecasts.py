"""Recalculate v10 seed-averaged statistics from the verified Revisi 4 forecast archive."""

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import analyze_jurnal_v4 as analysis


def average_prices(members):
    """Return a singleton prediction series after averaging prices, not losses."""
    return (tuple(tuple(map(mean, zip(*candles))) for candles in zip(*members)),)


def load_archive(path, manifest):
    digest = analysis.evaluation.sha(path)
    if (manifest.get("protocol") != "jurnal_revisi_v4"
            or manifest.get("mode") != "final"
            or digest != manifest["output_sha256"]["prediksi_skenario_open.csv"]):
        raise ValueError("Expected the checksum-verified final Revisi 4 forecast archive")
    data = defaultdict(dict)
    for row in analysis.evaluation.load_csv(path):
        tf, model = row["timeframe"], row["model"]
        seed = int(row["seed"]) if row["seed"] else None
        key = (int(row["fold"]), datetime.fromisoformat(row["timestamp"]))
        group = data[tf, model, seed]
        if key in group:
            raise ValueError(f"Duplicate timestamp in {tf}, {model}, seed {seed}: {key}")
        group[key] = tuple(analysis.baseline.values(row, prefix) for prefix in ("actual_", "a_", "c2_"))

    models = tuple(m for m in analysis.baseline.MODELS if m != "arima_corrected") + analysis.NEURAL
    expected = {(tf, model, seed) for tf in analysis.evaluation.EXPECTED for model in models
                for seed in (analysis.training.SEEDS if model in analysis.NEURAL else (None,))}
    if set(data) != expected:
        raise ValueError("Forecast archive has missing or unexpected timeframe/model/seed groups")

    for tf, count in analysis.evaluation.EXPECTED.items():
        reference = data[tf, "persistence", None]
        keys = sorted(reference)
        folds, stamps = zip(*keys)
        if (len(keys) != count or tuple(sorted(set(folds))) != analysis.training.FOLDS
                or list(stamps) != sorted(set(stamps))):
            raise ValueError(f"Unexpected evaluation targets in {tf}")
        actual = tuple(reference[key][0] for key in keys)
        original, repaired = {}, {}
        for model in models:
            seeds = analysis.training.SEEDS if model in analysis.NEURAL else (None,)
            members, corrected = [], []
            for seed in seeds:
                group = data[tf, model, seed]
                if set(group) != set(keys) or tuple(group[k][0] for k in keys) != actual:
                    raise ValueError(f"Unexpected targets for {tf}, {model}, seed {seed}")
                members.append(tuple(group[k][1] for k in keys))
                corrected.append(tuple(group[k][2] for k in keys))
            original[model] = average_prices(members) if model in analysis.NEURAL else tuple(members)
            # Apply the within-seed C2 repair before forming the ensemble.
            repaired[model] = average_prices(corrected) if model in analysis.NEURAL else tuple(corrected)
        original["arima_corrected"] = (tuple((p[0], max(p), min(p), p[3])
                                             for p in original["arima_original"][0]),)
        yield tf, folds, actual, original, repaired


def scores(actual, forecasts):
    return {model: tuple(tuple(analysis.losses(a, p) for a, p in zip(actual, series))
                         for series in members) for model, members in forecasts.items()}


def ensemble_tests(datasets, *, mse_benchmarks=False):
    for tf, folds, actual, original, repaired in datasets:
        errors = scores(actual, original)
        ablation = [(f"flf_{arch}", f"mse_{arch}") for arch in ("lstm", "bilstm")]
        for i, target in enumerate(analysis.TARGETS):
            series = analysis.distribution(original, errors, i)
            if mse_benchmarks:
                # Deduplicate identical deterministic forecasts without changing the main Holm family.
                baselines = {}
                for label in analysis.baseline.MODELS:
                    baselines.setdefault(series[label][1], label)
                pairs = [(b, m) for b in baselines.values() for m in analysis.NEURAL[2:]]
                yield from analysis.pairwise(tf, "mse_vs_benchmarks", target, pairs, series, folds)
                continue
            for family, pairs in (("primary", analysis.primary_pairs(series)), ("ablation", ablation)):
                yield from analysis.pairwise(tf, family, target, pairs, series, folds)
        if mse_benchmarks:
            continue
        c2 = analysis.distribution(repaired, scores(actual, repaired), 4)
        pairs = [(x, y) for x in analysis.NEURAL for y in analysis.REFERENCE]
        yield from analysis.pairwise(tf, "c2_exploratory", "ohlc", pairs, c2, folds)


def ensemble_mae(datasets):
    for tf, _, actual, original, repaired in datasets:
        for scenario, forecasts in (("A", original), ("C2", repaired)):
            for model, (errors,) in scores(actual, forecasts).items():
                yield {"timeframe": tf, "scenario": scenario, "model": model,
                       "ensemble_members": len(analysis.training.SEEDS) if model in analysis.NEURAL else 1,
                       "samples": len(actual), **{f"mae_{key}_pips": value
                       for key, value in zip(analysis.TARGETS, map(mean, zip(*errors)))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecasts", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for aggregate CSVs")
    args = parser.parse_args()
    target = args.output_dir.resolve()
    if target.exists():
        parser.error(f"Refusing to overwrite {target}")
    datasets = list(load_archive(args.forecasts, analysis.training.read_json(args.manifest)))
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".seed-averaged-", dir=target.parent) as tmp:
        stage = Path(tmp) / "output"
        stage.mkdir()
        for name, extended in (("DM_Seed_Averaged_Forecasts_Revisi4.csv", False),
                               ("DM_Seed_Averaged_MSE_vs_Benchmarks_Revisi4.csv", True)):
            rows = [{"seed_aggregation": "mean_price_then_absolute_loss", **row}
                    for row in ensemble_tests(datasets, mse_benchmarks=extended)]
            analysis.baseline.write_csv(stage / name, rows)
            print(f"Computed {len(rows)} comparisons: {name}", flush=True)
        analysis.baseline.write_csv(stage / "MAE_Seed_Averaged_Forecasts_Revisi4.csv", list(ensemble_mae(datasets)))
        stage.rename(target)
    print(f"Published aggregate results locally to {target}", flush=True)


if __name__ == "__main__":
    main()
