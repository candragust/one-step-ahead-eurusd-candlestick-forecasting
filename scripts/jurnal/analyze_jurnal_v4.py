"""Build journal tables from separate seed runs, never from averaged prices."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from itertools import combinations
from math import isclose
from pathlib import Path
from statistics import mean, median, stdev
from tempfile import TemporaryDirectory

import build_baselines_v1 as baseline
import evaluate_baselines_v1 as evaluation
import run_ablation_v1 as training

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dm_test.build_paper_evidence_audit import dm_result, holm_adjust, newey_west_long_run_variance


ROOT = training.ROOT
RESULTS = ROOT / "results_jurnal_revisi_v4"
TARGETS = (*training.COMPONENTS, "ohlc", "hlc")
NEURAL = ("flf_lstm", "flf_bilstm", "mse_lstm", "mse_bilstm")
REFERENCE = ("previous_close", "previous_close_wick")
ARTIFACTS = {"best_weights.h5", "predictions.csv", "history.csv", "metrics.json"}
LABELS = {**evaluation.SHORT_LABELS, "arima_original": "ARIMA tanpa penyesuaian koherensi OHLC",
          "arima_corrected": "ARIMA dengan penyesuaian koherensi OHLC",
          **dict(zip(NEURAL, ("FLF-LSTM", "FLF-BiLSTM", "MSE-LSTM", "MSE-BiLSTM")))}


def get_context(manifest, fingerprints):
    frames, previous_closes, gaps = {}, {}, []
    for tf, expected in evaluation.EXPECTED.items():
        contexts, closes = [], []
        for fold in training.FOLDS:
            context = evaluation.test_context(tf, fold, manifest)
            contexts.extend((fold, i, *row) for i, row in enumerate(context, 1))
            split = training.SPLITS / tf / f"fold{fold:02d}"
            train = split / "train_core.csv"
            rows = baseline.read_rows(train, fingerprints)
            validation = baseline.read_rows(split / "validation.csv", fingerprints)
            closes.extend([float(validation[-1]["close"]), *(r[2][3] for r in context[:-1])])
            gap = [(float(b["open"]) - float(a["close"])) * baseline.PIPS for a, b in zip(rows, rows[1:])]
            gaps.append({"timeframe": tf, "fold": fold, "samples": len(gap), "mean_pips": mean(gap),
                         "median_pips": median(gap), "sample_sd_pips": stdev(gap),
                         "mae_pips": mean(map(abs, gap)),
                         **{f"share_within_{k}_pip": mean(abs(x) <= k + 1e-10 for x in gap) for k in (1, 2, 5)}})
        times = [r[2] for r in contexts]
        if len(times) != expected or sorted(set(times)) != times:
            raise ValueError(f"Incorrect test coverage: {tf}")
        frames[tf] = contexts
        previous_closes[tf] = tuple(closes)
    return frames, previous_closes, gaps


def combine(frames, rows, date_key, *, check_origin=False):
    if len(frames) != len(rows):
        raise ValueError("Prediction coverage differs from the evaluation split")
    result = []
    for (fold, index, ts, origin, actual, atr), row in zip(frames, rows):
        if (int(row["fold"]) != fold or datetime.fromisoformat(row[date_key]) != ts
                or baseline.values(row, "true_") != actual):
            raise ValueError(f"Target or timestamp mismatch: fold {fold}, {ts}")
        if check_origin and (datetime.fromisoformat(row["origin_timestamp"]) != origin
                             or int(row["row_in_fold"]) != index):
            raise ValueError(f"Forecast origin mismatch: fold {fold}, {ts}")
        result.append(baseline.values(row, "pred_"))
    return tuple(result)


def load_baseline(frames):
    groups = defaultdict(list)
    for row in evaluation.load_csv(baseline.OUTPUT / "baseline_predictions.csv"):
        groups[row["timeframe"], row["model"]].append(row)
    if set(groups) != {(tf, model) for tf in frames for model in baseline.MODELS}:
        raise ValueError("Incorrect baseline groups")
    return {tf: {model: {None: combine(frames[tf], groups[tf, model], "timestamp", check_origin=True)}
                 for model in baseline.MODELS} for tf in frames}


def load_neural(frames, forecasts, fingerprints, baseline_manifest):
    runs = training.select_runs("full")
    missing = [run for run in runs if not (run.output_dir(False) / "manifest.json").is_file()]
    if missing:
        raise ValueError(f"Final analysis requires all 120 runs; {len(missing)} missing. Run training first.")
    pairs, protocols = defaultdict(dict), defaultdict(list)
    local_hashes, configs = {}, {}
    for run in runs:
        target = run.output_dir(False)
        path = target / "manifest.json"
        if path.resolve() != path:
            raise ValueError(f"Unexpected manifest location: {path}")
        stored = training.read_json(path)
        protocol = stored["protocol"]
        if (protocol["run"] != vars(run) or protocol["smoke"] is not False
                or protocol["experiment"] != "jurnal_ablation_v1"
                or protocol.get("tensorflow_op_determinism") is not True
                or protocol.get("optimizer") != "Nadam"
                or protocol["early_stopping"] != {"monitor": training.MONITOR, "patience": training.PATIENCE,
                                                 "restore_best_weights": True}
                or set(stored["output_sha256"]) != ARTIFACTS):
            raise ValueError(f"Wrong training protocol: {target}")
        variant = run.timeframe, run.architecture
        required = {training.CONFIGS[variant], Path(training.__file__).resolve(), run.split_dir / "metadata.json"}
        if not {p.relative_to(ROOT).as_posix() for p in required} <= protocol["input_sha256"].keys():
            raise ValueError(f"Training manifest is missing configuration or code fingerprints: {target}")
        params = {k: v for k, v in protocol["hyperparameters"].items() if k != "seed"}
        signature = params, protocol["environment"], protocol.get("recurrent_kernel")
        if protocol["hyperparameters"]["seed"] != run.seed or configs.setdefault(variant, signature) != signature:
            raise ValueError(f"Inconsistent training environment or hyperparameters: {target}")
        for name, digest in stored["output_sha256"].items():
            artifact = target / name
            if artifact.resolve() != artifact or evaluation.sha(artifact) != digest:
                raise ValueError(f"Artifact checksum mismatch: {artifact}")
        for name, digest in protocol["input_sha256"].items():
            source = ROOT / name
            if not source.is_relative_to(ROOT) or source.resolve() != source:
                raise ValueError(f"Unexpected training input: {source}")
            if name not in local_hashes:
                local_hashes[name] = evaluation.sha(source)
            if local_hashes[name] != digest:
                raise ValueError(f"Training input differs from manifest: {source}")
        for segment in training.SEGMENTS:
            split = (run.split_dir / f"{segment}.csv").relative_to(ROOT).as_posix()
            if protocol["input_sha256"].get(split) != baseline_manifest["input_sha256"][split]:
                raise ValueError(f"Training and baseline splits differ: {split}")
        metrics = training.read_json(target / "metrics.json")
        key = run.timeframe, run.architecture, run.seed, run.fold
        pairs[key][run.loss] = metrics["initial_weights_sha256"]
        protocols[key].append({k: v for k, v in protocol.items() if k != "run"})
        rows = evaluation.load_csv(target / "predictions.csv")
        if any(int(row["seed"]) != run.seed for row in rows):
            raise ValueError(f"Wrong prediction seed: {target}")
        frames_in_fold = [r for r in frames[run.timeframe] if r[0] == run.fold]
        candle = combine(frames_in_fold, rows, "datetime")
        model = f"{run.loss}_{run.architecture}"
        seeds = forecasts[run.timeframe].setdefault(model, {})
        seeds[run.seed] = seeds.get(run.seed, ()) + candle
        fingerprints[path.relative_to(ROOT).as_posix()] = evaluation.sha(path)
    if any(len(set(v.values())) != 1 or protocols[k][0] != protocols[k][1] for k, v in pairs.items()):
        raise ValueError("Paired FLF/MSE runs do not share initial weights and training protocol")


def adjustment(candle, lag):
    c1 = (lag, *candle[1:])
    c2 = (lag, max(c1), min(c1), c1[3])
    return c1, c2


def losses(actual, prediction):
    errors = tuple(abs(a - p) * baseline.PIPS for a, p in zip(actual, prediction))
    return (*errors, mean(errors), mean(errors[1:]))


def metrics(context, prediction):
    actual = [r[4] for r in context]
    rows = [losses(a, p) for a, p in zip(actual, prediction)]
    hits = [evaluation.body_sign(a) == evaluation.body_sign(p) for a, p in zip(actual, prediction)]
    group = defaultdict(list)
    for i, row in enumerate(context):
        group[row[0]].append(i)
    r2 = mean(evaluation.r_squared([actual[i][j] for i in batch], [prediction[i][j] for i in batch])
              for batch in group.values() for j in (1, 2, 3))
    incoherent = sum(not baseline.coherent(p) for p in prediction)
    mean_losses = tuple(map(mean, zip(*rows)))
    return ({**dict(zip(TARGETS, mean_losses)), "r2_hlc": r2, "body_da": mean(hits),
             "mae_ohlc_over_atr12": mean_losses[4] / mean(r[5] for r in context),
             "incoherent_candles": incoherent, "incoherent_share": incoherent / len(context),
             "range_mae_pips": mean(abs((a[1] - a[2]) - (p[1] - p[2])) * baseline.PIPS
                                    for a, p in zip(actual, prediction))}, rows, hits)


def pooled(series):
    return tuple(map(mean, zip(*series)))


def summarize(records, keys):
    return {label + "_" + stat: (mean(x[label] for x in records) if stat == "mean"
                                  else stdev(x[label] for x in records) if len(records) > 1 else None)
            for label in keys for stat in ("mean", "sd")}


def fold_groups(values, folds):
    return [[value for value, group in zip(values, folds) if group == fold] for fold in training.FOLDS]


def confidence(values, folds, block):
    return evaluation.bootstrap_da(fold_groups(values, folds), block, evaluation.BOOTSTRAP_SEED)


def pairwise(tf, family, component, pairs, series, folds):
    block = evaluation.BLOCK[tf]
    records = []
    for a, b in pairs:
        loss_a, sig_a = series[a]
        loss_b, sig_b = series[b]
        if family == "ablation":
            ds = pooled([tuple(x - y for x, y in zip(xseed, yseed))
                         for xseed, yseed in zip(loss_a, loss_b)])
        else:
            ds = tuple(x - y for x, y in zip(pooled(loss_a), pooled(loss_b)))
        diff = mean(ds)
        if sig_a == sig_b:
            status = "Identical forecasts"
        elif not any(ds):
            status = "Identical losses"
        elif min(ds) == max(ds) or newey_west_long_run_variance(ds, folds, block) <= 0:
            status = "DM not estimable"
        else:
            status = "ok"
        row = {"timeframe": tf, "family": family, "target": component, "model_a": a, "model_b": b,
               "samples": len(ds), "hac_lag": block, "bootstrap_block": block, "status": status,
               "mean_difference_pips": diff, "dm_hln": None, "p_raw": None, "p_holm": None,
               "ci95_low": None, "ci95_high": None, "p_robust_lower_lag": None, "p_robust_higher_lag": None,
               "ci_lower_block_low": None, "ci_lower_block_high": None,
               "ci_higher_block_low": None, "ci_higher_block_high": None}
        if status == "ok":
            result = dm_result(ds, folds, block)
            row["dm_hln"], row["p_raw"] = result["hln_statistic"], result["hln_p_student_t"]
            row["ci95_low"], row["ci95_high"] = confidence(ds, folds, block)
            for title, lag in (("lower", block - 2), ("higher", block + 2)):
                if newey_west_long_run_variance(ds, folds, lag) > 0:
                    row[f"p_robust_{title}_lag"] = dm_result(ds, folds, lag)["hln_p_student_t"]
                row[f"ci_{title}_block_low"], row[f"ci_{title}_block_high"] = confidence(ds, folds, lag)
        records.append(row)
    for raw, adjusted in (("p_raw", "p_holm"), ("p_robust_lower_lag", "p_holm_lower_lag"),
                          ("p_robust_higher_lag", "p_holm_higher_lag")):
        for row in records:
            row.setdefault(adjusted, None)
        holm_adjust([r for r in records if r[raw] is not None], raw, adjusted)
    return records


def distribution(forecast_sets, error_sets, index):
    return {model: (tuple(tuple(x[index] for x in rows) for rows in error_sets[model]),
                    tuple(tuple((p[index],) if index < 4 else p[1:] if index == 5 else p for p in seed)
                          for seed in forecasts)) for model, forecasts in forecast_sets.items()}


def primary_pairs(series):
    # Retain one representative for identical deterministic forecasts in each target family.
    labels, known = [], set()
    for model in (*baseline.MODELS, *NEURAL[:2]):
        signature = series[model][1]
        if model in baseline.MODELS:
            if signature in known:
                continue
            known.add(signature)
        labels.append(model)
    return combinations(labels, 2)


def collect(frames, previous_closes, forecasts, gaps, final):
    a, b, c, d, e, details, c1c2, lag_rows, coherence_only = ([] for _ in range(9))
    for tf, context in frames.items():
        folds = [r[0] for r in context]
        lag = previous_closes[tf]
        if (tuple(p[3] for p in forecasts[tf]["persistence"][None]) != lag
                or tuple((p,) * 4 for p in lag) != forecasts[tf]["previous_close"][None]):
            raise ValueError("Baseline lag sources disagree")
        for (fold, index, ts, origin, actual, _), close in zip(context, lag):
            lag_rows.append({"timeframe": tf, "fold": fold, "timestamp": ts, "origin_timestamp": origin,
                             "open_actual": actual[0], "previous_close": close,
                             "opening_gap_pips": (actual[0] - close) * baseline.PIPS})
        original, corrected, orig_losses, corr_losses, per_model = {}, {}, {}, {}, {}
        for model, seeds in forecasts[tf].items():
            cohort, indicators, e_rows = [], [], []
            original[model], orig_losses[model] = [], []
            corrected[model], corr_losses[model] = [], []
            ordered = training.SEEDS if model in NEURAL else (None,)
            if set(seeds) != set(ordered):
                raise ValueError(f"Unexpected seeds: {tf}, {model}")
            for seed in ordered:
                pred = seeds[seed]
                if len(pred) != len(context):
                    raise ValueError(f"Incomplete forecast series: {tf}, {model}, {seed}")
                m, errs, hits = metrics(context, pred)
                prefix = {"timeframe": tf, "model": model, "label": LABELS[model], "seed": seed,
                          "loss": model.split("_", 1)[0] if model in NEURAL else None}
                original[model].append(pred)
                orig_losses[model].append(errs)
                indicators.append(hits)
                cohort.append(m)
                details.append({**prefix, "scenario": "A", **m})
                if model in NEURAL:
                    clipped = [(p[0], max(p), min(p), p[3]) for p in pred]
                    clipped_metrics, _, _ = metrics(context, clipped)
                    coherence_only.append({**prefix, **clipped_metrics})
                if model == "arima_corrected":
                    continue
                one, two = map(tuple, zip(*(adjustment(p, close) for p, close in zip(pred, lag))))
                m1, err1, _ = metrics(context, one)
                m2, err2, _ = metrics(context, two)
                if (m1["hlc"] != m["hlc"] or m2["close"] != m["close"] or m2["open"] != m1["open"]
                        or m1["body_da"] != m2["body_da"] or m2["incoherent_candles"]
                        or not isclose(m1["ohlc"], (m1["open"] + 3 * m["hlc"]) / 4, abs_tol=1e-12)):
                    raise ValueError(f"Scenario C invariant failed: {tf} {model} {seed}")
                if model in REFERENCE and (pred != one or pred != two):
                    raise ValueError(f"Anchored baseline changed: {model}")
                corrected[model].append(two)
                corr_losses[model].append(err2)
                details.extend(({**prefix, "scenario": "C1", **m1}, {**prefix, "scenario": "C2", **m2}))
                e_rows.append({"ohlc_a": m["ohlc"], "ohlc_c1": m1["ohlc"], "ohlc_c2": m2["ohlc"],
                               "hlc_c2": m2["hlc"], "delta_c1_a": m1["ohlc"] - m["ohlc"],
                               "delta_c2_c1": m2["ohlc"] - m1["ohlc"],
                               **{f"{k}_{s}": item[k] for k in ("incoherent_candles", "incoherent_share")
                                  for s, item in (("c1", m1), ("c2", m2))}})
                for frame, close, p, x, y, l0, l1, l2 in zip(context, lag, pred, one, two, errs, err1, err2):
                    row = {**prefix, "fold": frame[0], "timestamp": frame[2], "origin_timestamp": frame[3],
                           "previous_close": close, "high_changed_c2": x[1] != y[1], "low_changed_c2": x[2] != y[2]}
                    for name, candle in (("actual", frame[4]), ("a", p), ("c1", x), ("c2", y)):
                        row.update({f"{name}_{key}": value for key, value in zip(training.COMPONENTS, candle)})
                        row[f"{name}_incoherent"] = not baseline.coherent(candle)
                    for name, error in (("a", l0), ("c1", l1), ("c2", l2)):
                        row.update({f"{name}_loss_{key}_pips": value for key, value in zip(TARGETS, error)})
                    c1c2.append(row)
            row = {"timeframe": tf, "model": model, "label": LABELS[model], "seeds": len(cohort) if model in NEURAL else None}
            a.append({**row, **summarize(cohort, TARGETS)})
            nonflat = any(evaluation.body_sign(p) for pred in seeds.values() for p in pred)
            ci = confidence(pooled(indicators), folds, evaluation.BLOCK[tf]) if nonflat else (None, None)
            actual_da = [evaluation.body_sign(r[4]) for r in context]
            d.append({**row, **summarize(cohort, tuple(k for k in cohort[0] if k not in TARGETS)),
                      "body_da_ci95_low": ci[0], "body_da_ci95_high": ci[1],
                      "always_flat": not nonflat, "actual_up": actual_da.count(1),
                      "actual_down": actual_da.count(-1), "actual_flat": actual_da.count(0),
                      "always_up_accuracy": mean(x == 1 for x in actual_da)})
            if e_rows:
                e.append({**row, **summarize(e_rows, tuple(e_rows[0]))})
            per_model[model] = cohort
        if final:
            ablation = [(f"flf_{arch}", f"mse_{arch}") for arch in ("lstm", "bilstm")]
            for m1, m2 in ablation:
                for target in ("ohlc", "hlc", "close"):
                    diffs = [x[target] - y[target] for x, y in zip(per_model[m1], per_model[m2])]
                    c.append({"timeframe": tf, "architecture": m1[4:], "target": target,
                              **{f"difference_seed_{seed}": val for seed, val in zip(training.SEEDS, diffs)},
                              "flf_mean": mean(x[target] for x in per_model[m1]),
                              "flf_sd": stdev(x[target] for x in per_model[m1]),
                              "mse_mean": mean(x[target] for x in per_model[m2]),
                              "mse_sd": stdev(x[target] for x in per_model[m2]),
                              "difference_mean": mean(diffs), "difference_sd": stdev(diffs),
                              "flf_wins": sum(x < 0 for x in diffs)})
            for i, target in enumerate(TARGETS):
                series = distribution(original, orig_losses, i)
                b.extend(pairwise(tf, "primary", target, primary_pairs(series), series, folds))
                b.extend(pairwise(tf, "ablation", target, ablation, series, folds))
            series = distribution({k: v for k, v in corrected.items() if v}, corr_losses, 4)
            b.extend(pairwise(tf, "c2_exploratory", "ohlc", [(x, y) for x in NEURAL for y in REFERENCE], series, folds))
    return {"tabel_a_mae": a, "tabel_b_dm_hln": b, "tabel_c_ablasi": c, "tabel_d_metrik_pendukung": d,
            "tabel_e_skenario_open": e, "metrik_per_seed": details, "prediksi_skenario_open": c1c2,
            "opening_gap_training": gaps, "opening_gap_test": lag_rows, "diagnostik_koherensi_saja": coherence_only}


def publish(tables, fingerprints, mode):
    destination = RESULTS / mode
    if destination.resolve() != destination:
        raise ValueError(f"Unexpected output path: {destination}")
    RESULTS.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".jurnal_v4-", dir=RESULTS) as directory:
        stage = Path(directory)
        for name, rows in tables.items():
            if rows:
                baseline.write_csv(stage / f"{name}.csv", rows)
        training.write_json(stage / "manifest.json", {
            "mode": mode, "protocol": "jurnal_revisi_v4", "seed_aggregation": "mean_absolute_loss_at_each_timestamp",
            "forecast_ensemble": False, "bootstrap_reps": evaluation.REPETITIONS,
            "bootstrap_seed": evaluation.BOOTSTRAP_SEED, "main_lags_and_blocks": evaluation.BLOCK,
            "input_sha256": fingerprints, "output_sha256": {p.name: evaluation.sha(p) for p in sorted(stage.iterdir())},
        })
        if destination.exists():
            for p in stage.iterdir():
                target = destination / p.name
                if target.resolve() != target or not target.is_file() or evaluation.sha(p) != evaluation.sha(target):
                    raise FileExistsError(f"Preserving a different published result: {target}")
            print(f"Verified identical outputs: {destination}")
        else:
            stage.rename(destination)
            print(f"Wrote results: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("baseline", "final"))
    args = parser.parse_args()
    manifest = evaluation.verified_inputs()
    paths = [baseline.OUTPUT / "manifest.json", Path(__file__).resolve(), Path(evaluation.__file__).resolve(),
             ROOT / "scripts" / "dm_test" / "build_paper_evidence_audit.py"]
    fingerprints = {p.relative_to(ROOT).as_posix(): evaluation.sha(p) for p in paths}
    frames, previous_closes, gaps = get_context(manifest, fingerprints)
    predictions = load_baseline(frames)
    if args.mode == "final":
        try:
            load_neural(frames, predictions, fingerprints, manifest)
        except ValueError as exc:
            parser.exit(1, f"{exc}\n")
    publish(collect(frames, previous_closes, predictions, gaps, args.mode == "final"), fingerprints, args.mode)


if __name__ == "__main__":
    main()
