"""Audit and run the full paired FLF/MSE journal experiment."""

from __future__ import annotations

import argparse
import csv
import importlib
import math
import os
import shutil
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import run_ablation_v1 as runner


ARTIFACTS = {"best_weights.h5", "predictions.csv", "history.csv", "metrics.json"}
GENERIC_KERNEL_RUNS = {("h4", "bilstm")}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def safe_destination(path: Path) -> None:
    if not path.is_relative_to(runner.OUTPUT) or path.resolve() != path:
        raise ValueError(f"Output path points outside its designated location: {path}")


@contextmanager
def lock_output():
    safe_destination(runner.OUTPUT)
    runner.OUTPUT.mkdir(exist_ok=True)
    path = runner.OUTPUT / ".full_run.lock"
    safe_destination(path)
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("Another full run or smoke check owns the output directory") from error
        yield


def prepare_environment(device_name: str):
    if device_name == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import numpy as np
    import pandas as pd
    import tensorflow as tf

    tf.config.experimental.enable_op_determinism()
    gpus = tf.config.list_physical_devices("GPU")
    if device_name == "gpu" and not gpus:
        raise RuntimeError("No TensorFlow GPU detected in the selected environment")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    device = "/GPU:0" if device_name == "gpu" else "/CPU:0"
    sys.path.insert(0, str(runner.ROOT))
    legacy = {name: importlib.import_module(module) for name, module in runner.IMPLEMENTATIONS.items()}
    return tf, pd, np, device, legacy


def uses_generic_kernel(run, device) -> bool:
    return device == "/GPU:0" and (run.timeframe, run.architecture) in GENERIC_KERNEL_RUNS


def make_manifest(run, hp, config, model, tf, pd, np, smoke, device):
    manifest = runner.make_manifest(run, hp, config, model, tf, np, pd, smoke, device)
    if uses_generic_kernel(run, device):
        manifest["recurrent_kernel"] = "keras_generic_gpu"
        path = Path(__file__).resolve()
        manifest["input_sha256"][path.relative_to(runner.ROOT).as_posix()] = runner.fingerprint(path)
    return manifest


@contextmanager
def recurrent_kernel(run, legacy, device):
    if not uses_generic_kernel(run, device):
        yield
        return
    # TF 2.10/cuDNN stalls on this Windows BiLSTM. Keep the same LSTM math
    # and weights, but route both directions to the generic GPU kernel.
    original = legacy.LSTM

    class GenericLSTM(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._could_use_gpu_kernel = False

    legacy.LSTM = GenericLSTM
    try:
        yield
    finally:
        legacy.LSTM = original


def train(run, model, hp, split, manifest, target, tf, np, pd, device):
    with recurrent_kernel(run, model, device):
        runner.train_one(run, model, hp, split, manifest, target, tf, np, pd, device)


def audit_result(target: Path, manifest: dict, actual) -> str:
    for name in (*ARTIFACTS, "manifest.json"):
        safe_destination(target / name)
    stored = runner.read_json(target / "manifest.json")
    if stored["protocol"] != manifest or set(stored["output_sha256"]) != ARTIFACTS:
        raise ValueError(f"Unexpected protocol or artifact list in {target}")
    for name, expected in stored["output_sha256"].items():
        if runner.fingerprint(target / name) != expected:
            raise ValueError(f"Checksum mismatch in {target / name}")

    run = manifest["run"]
    rows = read_rows(target / "predictions.csv")
    if len(rows) != len(actual):
        raise ValueError(f"Unexpected number of predictions in {target}")
    for row, expected in zip(rows, actual.to_dict("records")):
        if (row["datetime"] != expected["datetime"] or int(row["fold"]) != run["fold"]
                or int(row["seed"]) != run["seed"]):
            raise ValueError(f"Timestamp, fold, or seed mismatch in {target}")
        for component in runner.COMPONENTS:
            if (float(row[f"true_{component}"]) != expected[component]
                    or not math.isfinite(float(row[f"pred_{component}"]))):
                raise ValueError(f"Invalid prediction or actual value in {target}")

    history = read_rows(target / "history.csv")
    metrics = runner.read_json(target / "metrics.json")
    if not 1 <= len(history) <= manifest["hyperparameters"]["epochs"]:
        raise ValueError(f"Invalid epoch count in {target}")
    validation = [float(row[runner.MONITOR]) for row in history]
    if not all(math.isfinite(float(row[name])) for row in history
               for name in ("loss", "val_loss", runner.MONITOR)):
        raise ValueError(f"Nonfinite training or validation result in {target}")
    best = min(range(len(validation)), key=validation.__getitem__)
    if (metrics["samples"] != len(rows) or metrics["epochs_run"] != len(history)
            or metrics["best_epoch"] != best + 1
            or not math.isclose(metrics["best_validation_ohlc_mae_pips"], validation[best])):
        raise ValueError(f"Checkpoint summary mismatch in {target}")
    return metrics["initial_weights_sha256"]


def pair_id(run: runner.Run) -> tuple:
    return run.timeframe, run.architecture, run.fold, run.seed


def verify_paired_weights(pairs: dict, run: runner.Run, weights: str) -> None:
    key = pair_id(run)
    first = pairs.setdefault(key, weights)
    if first != weights:
        raise ValueError(f"FLF and MSE initial weights differ for {key}")


def check_eval_timestamps(timeframe, frames, pd) -> None:
    root = runner.SPLITS / timeframe
    tune = read_rows(root / "fold_schedule_tuning.csv")
    last_tune = max(pd.Timestamp(row["test_end"]) for row in tune)
    test = pd.concat([frames[timeframe, fold]["test"] for fold in runner.FOLDS], ignore_index=True)
    ts = pd.to_datetime(test["datetime"], errors="raise")
    if not ts.is_unique or not ts.is_monotonic_increasing or ts.iloc[0] <= last_tune:
        raise ValueError(f"Overlapping tuning and evaluation targets for {timeframe}")
    evidence_path = runner.ROOT / "results" / "dm_test" / timeframe / f"dm_input_{timeframe}_fold19_21.csv"
    evidence = pd.read_csv(evidence_path, float_precision="round_trip")
    folds = [fold for fold in runner.FOLDS for _ in range(len(frames[timeframe, fold]["test"]))]
    if (not ts.equals(pd.to_datetime(evidence["timestamp"])) or folds != evidence["fold"].tolist()
            or any(test[name].tolist() != evidence[f"true_{name}"].tolist() for name in runner.COMPONENTS)):
        raise ValueError(f"Evaluation targets differ from the original scored candles for {timeframe}")
    print(f"{timeframe.upper()}: {len(tune)} tuning folds, {len(ts)} matched test candles", flush=True)


def preflight(runs, models, tf, pd, np, device):
    runner.verify_schedule()
    if len(runs) != 120 or len(set(runs)) != 120 or len({pair_id(run) for run in runs}) != 60:
        raise ValueError("Expected 120 runs in 60 FLF/MSE pairs")
    frames = {}
    validated_windows = set()
    ready = []
    pairs = {}
    for run in runs:
        split = run.timeframe, run.fold
        if split not in frames:
            frames[split] = runner.read_split(run, pd, np)
        model = models[run.architecture]
        config, hp = runner.training_params(run, model, smoke=False)
        window = (*split, run.architecture)
        if window not in validated_windows:
            runner.build_sequences(frames[split], model, hp.window, np)
            validated_windows.add(window)
        manifest = make_manifest(run, hp, config, model, tf, pd, np, False, device)
        target = run.output_dir(False)
        safe_destination(target)
        complete = target.exists()
        if complete:
            weights = audit_result(target, manifest, frames[split]["test"])
            verify_paired_weights(pairs, run, weights)
        ready.append((run, hp, manifest, complete))

    for timeframe in sorted({run.timeframe for run in runs}):
        check_eval_timestamps(timeframe, frames, pd)

    complete = sum(job[3] for job in ready)
    free_gib = shutil.disk_usage(runner.ROOT).free / 1024**3
    print(f"TensorFlow {tf.__version__}, {device}; {free_gib:.1f} GiB free", flush=True)
    print(f"Preflight passed: {complete} verified, {len(ready)-complete} pending", flush=True)
    return frames, ready, pairs


def smoke_check(frames, models, tf, pd, np, device):
    pairs = {}
    with TemporaryDirectory(prefix=".jurnal_smoke-", dir=runner.OUTPUT) as directory:
        for timeframe, architecture in runner.CONFIGS:
            for loss in ("flf", "mse"):
                run = runner.Run(timeframe, architecture, 42, 19, loss)
                model = models[architecture]
                config, hp = runner.training_params(run, model, smoke=True)
                manifest = make_manifest(run, hp, config, model, tf, pd, np, True, device)
                target = Path(directory) / timeframe / architecture / loss
                safe_destination(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                split = frames[timeframe, run.fold]
                print(f"Smoke test: {timeframe.upper()} {architecture} {loss}", flush=True)
                train(run, model, hp, split, manifest, target, tf, np, pd, device)
                weights = audit_result(target, manifest, split["test"])
                verify_paired_weights(pairs, run, weights)
    print("Eight smoke runs passed; all four FLF/MSE pairs had identical initial weights", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true", help="Preflight, then train pending runs")
    action.add_argument("--smoke", action="store_true", help="Preflight and one epoch for each FLF/MSE pair")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    args = parser.parse_args()

    safe_destination(runner.OUTPUT)
    with lock_output() if args.execute or args.smoke else nullcontext():
        tf, pd, np, device, models = prepare_environment(args.device)
        frames, ready, pairs = preflight(runner.select_runs("full"), models, tf, pd, np, device)
        if args.smoke:
            smoke_check(frames, models, tf, pd, np, device)
        elif args.execute:
            for index, (run, hp, manifest, complete) in enumerate(ready, 1):
                if complete:
                    continue
                target = run.output_dir(False)
                safe_destination(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                split = frames[run.timeframe, run.fold]
                print(f"[{index}/{len(ready)}] {target.relative_to(runner.ROOT)}", flush=True)
                train(run, models[run.architecture], hp, split, manifest, target, tf, np, pd, device)
                weights = audit_result(target, manifest, split["test"])
                verify_paired_weights(pairs, run, weights)
            print(f"Completed and verified: {len(ready)} runs", flush=True)


if __name__ == "__main__":
    main()
