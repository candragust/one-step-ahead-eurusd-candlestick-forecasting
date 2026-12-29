"""Train paired FLF and MSE models on the existing TVT v02 splits."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import itertools
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "results" / "splits" / "tvt_v02"
OUTPUT = ROOT / "results_jurnal_ablation_v1"
SEEDS = (42, 123, 2024, 177850, 692169)
FOLDS = (19, 20, 21)
COMPONENTS = ("open", "high", "low", "close")
SEGMENTS = ("train_core", "validation", "test")
IMPLEMENTATIONS = {
    "lstm": "FLF_LSTM.lstm_flf_experiment_tvt_v01",
    "bilstm": "FLF_BILSTM.bilstm_flf_experiment_tvt_v01",
}
CONFIGS = {
    ("h4", "lstm"): ROOT / "FLF_LSTM" / "lstm_flf_config_h4_tvt_v02_best.json",
    ("h4", "bilstm"): ROOT / "FLF_BILSTM" / "bilstm_flf_config_h4_tvt_v02_best.json",
    ("d1", "lstm"): ROOT / "FLF_LSTM" / "configs" / "d1_ohlc" / "lstm_flf_config_d1_tvt_v02_best.json",
    ("d1", "bilstm"): ROOT / "FLF_BILSTM" / "configs" / "d1_ohlc" / "bilstm_flf_config_d1_tvt_v02_best.json",
}
PATIENCE = 5
MONITOR = "val_ohlc_mae_pips"


@dataclass(frozen=True)
class Run:
    timeframe: str
    architecture: str
    seed: int
    fold: int
    loss: str

    @property
    def split_dir(self) -> Path:
        return SPLITS / self.timeframe / f"fold{self.fold:02d}"

    def output_dir(self, smoke: bool) -> Path:
        root = OUTPUT / "smoke" if smoke else OUTPUT
        return root / self.timeframe / self.architecture / self.loss / f"seed{self.seed}" / f"fold{self.fold:02d}"


def select_runs(scope: str) -> list[Run]:
    if scope in ("smoke", "pilot"):
        return [Run("h4", "lstm", 42, 19, loss) for loss in ("flf", "mse")]
    return [Run(*values) for values in itertools.product(
        ("h4", "d1"), ("lstm", "bilstm"), SEEDS, FOLDS, ("flf", "mse")
    )]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_schedule() -> None:
    for timeframe in ("h4", "d1"):
        for role, expected in (("tuning", tuple(range(13, 19))), ("evaluation", FOLDS)):
            path = SPLITS / timeframe / f"fold_schedule_{role}.csv"
            with path.open(encoding="utf-8-sig", newline="") as handle:
                folds = tuple(int(row["fold"]) for row in csv.DictReader(handle))
            if folds != expected:
                raise ValueError(f"Unexpected folds in {path}: {folds}")


def read_split(run: Run, pd, np) -> dict:
    metadata = read_json(run.split_dir / "metadata.json")
    if metadata["fold"] != run.fold or metadata["profile"] != run.timeframe:
        raise ValueError(f"Unexpected split metadata in {run.split_dir}")

    frames = {}
    last_timestamp = None
    for segment in SEGMENTS:
        path = run.split_dir / f"{segment}.csv"
        frame = pd.read_csv(path, float_precision="round_trip", dtype={"datetime": str})
        if list(frame.columns) != ["datetime", *COMPONENTS] or frame.empty:
            raise ValueError(f"Expected a nonempty OHLC split in {path}")
        timestamps = pd.to_datetime(frame["datetime"], errors="raise")
        if timestamps.hasnans or not timestamps.is_unique or not timestamps.is_monotonic_increasing:
            raise ValueError(f"Invalid timestamp order in {path}")
        if last_timestamp is not None and timestamps.iloc[0] <= last_timestamp:
            raise ValueError(f"Segments overlap in {run.split_dir}")
        if (len(frame) != metadata[f"{segment}_samples"]
                or timestamps.iloc[0] != pd.Timestamp(metadata[f"{segment}_start"])
                or timestamps.iloc[-1] != pd.Timestamp(metadata[f"{segment}_end"])):
            raise ValueError(f"Segment does not match metadata: {path}")
        values = frame.loc[:, list(COMPONENTS)].to_numpy(dtype=np.float64)
        opened, high, low, closed = values.T
        invalid = (low > np.minimum(opened, closed)) | (high < np.maximum(opened, closed))
        if not np.isfinite(values).all() or (values <= 0).any() or invalid.any():
            raise ValueError(f"Invalid actual OHLC values in {path}")
        last_timestamp = timestamps.iloc[-1]
        frames[segment] = frame
    return frames


def build_sequences(frames, legacy, window, np):
    values = {name: frame.loc[:, list(COMPONENTS)].to_numpy(dtype=np.float32)
              for name, frame in frames.items()}
    train = values["train_core"]
    if len(train) <= window:
        raise ValueError("Training history is shorter than the configured window")
    train_scaled, _, center, scale = legacy.standardize(train, train)
    val_scaled = legacy.apply_standardize(values["validation"], center, scale)
    test_scaled = legacy.apply_standardize(values["test"], center, scale)
    val_history = np.concatenate((train_scaled[-window:], val_scaled))
    pretest = np.concatenate((train_scaled, val_scaled))
    test_history = np.concatenate((pretest[-window:], test_scaled))

    train_set = legacy.make_dataset(train_scaled, train_scaled, window)
    val_set = legacy.make_dataset(val_history, val_history, window)
    test_set = legacy.make_dataset(test_history, test_history, window)
    if len(val_set[1]) != len(val_scaled) or len(test_set[1]) != len(test_scaled):
        raise ValueError("Validation or test targets do not cover the complete segment")
    if not np.array_equal(val_set[1], val_scaled) or not np.array_equal(test_set[1], test_scaled):
        raise ValueError("Validation or test targets are misaligned")
    return train_set, val_set, test_set[0], center, scale


def make_manifest(run, hp, config, legacy, tf, np, pd, smoke, device):
    inputs = [config, Path(legacy.__file__), Path(__file__), run.split_dir / "metadata.json"]
    inputs += [run.split_dir / f"{segment}.csv" for segment in SEGMENTS]
    return {
        "run": asdict(run),
        "experiment": "jurnal_ablation_v1",
        "smoke": smoke,
        "hyperparameters": asdict(hp),
        "early_stopping": {"monitor": MONITOR, "patience": PATIENCE, "restore_best_weights": True},
        "optimizer": "Nadam",
        "tensorflow_op_determinism": True,
        "input_sha256": {p.resolve().relative_to(ROOT).as_posix(): fingerprint(p) for p in inputs},
        "environment": {
            "python": platform.python_version(), "tensorflow": tf.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "platform": platform.platform(),
            "device": device,
            "gpu": [tf.config.experimental.get_device_details(gpu).get("device_name", gpu.name)
                    for gpu in tf.config.get_visible_devices("GPU")],
        },
    }


def check_completed(target: Path, manifest: dict, resume: bool) -> bool:
    if not target.exists():
        return False
    if not resume:
        raise FileExistsError(f"Result already exists: {target}; use --resume")
    stored = read_json(target / "manifest.json")
    if stored["protocol"] != manifest:
        raise ValueError(f"Existing result has a different protocol or environment: {target}")
    for name, expected in stored["output_sha256"].items():
        if fingerprint(target / name) != expected:
            raise ValueError(f"Existing result failed integrity checks: {target / name}")
    print(f"Skipping completed run: {target.relative_to(ROOT)}", flush=True)
    return True


def training_params(run: Run, legacy, smoke: bool):
    config = CONFIGS[run.timeframe, run.architecture]
    raw = read_json(config)
    fallback = {"dropout": 0.0, "recurrent_dropout": 0.0, "l2_reg": 0.0}
    hp = legacy.HyperParams(**{
        name: raw[name] if name in raw else fallback[name] for name in legacy.HyperParams.__annotations__
    })
    hp.seed = run.seed
    hp.output_activation = hp.output_activation or None
    if smoke:
        hp.epochs = 1
    return config, hp


def train_one(run, legacy, hp, frames, manifest, target, tf, np, pd, device):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(run.seed)
    train, val, test, center, scale = build_sequences(frames, legacy, hp.window, np)

    with tf.device(device):
        model = legacy.build_model(hp, len(COMPONENTS))
        initial_weights = hashlib.sha256()
        for weights in model.get_weights():
            initial_weights.update(weights.tobytes())

        def ohlc_mae_pips(y_true, y_pred):
            # Undo per-component scaling before averaging so each price component has equal weight.
            price_scale = tf.cast(scale, y_pred.dtype) * 10000.0
            return tf.reduce_mean(tf.abs(y_true - y_pred) * price_scale, axis=-1)

        loss = (legacy.make_flf_loss(hp.lambda_coef, hp.sigma_coef)
                if run.loss == "flf" else tf.keras.losses.MeanSquaredError())
        model.compile(
            optimizer=tf.keras.optimizers.Nadam(learning_rate=hp.lr, beta_1=hp.beta1, beta_2=hp.beta2),
            loss=loss,
            metrics=[tf.keras.metrics.MeanMetricWrapper(ohlc_mae_pips, name="ohlc_mae_pips")],
        )
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor=MONITOR, mode="min", patience=PATIENCE, restore_best_weights=True,
        )
        with TemporaryDirectory(prefix=".working-", dir=target.parent) as directory:
            staging = Path(directory)
            checkpoint = tf.keras.callbacks.ModelCheckpoint(
                str(staging / "best_weights.h5"), monitor=MONITOR, mode="min",
                save_best_only=True, save_weights_only=True,
            )
            history = model.fit(
                *train, validation_data=val, epochs=hp.epochs, batch_size=hp.batch, verbose=2,
                callbacks=[checkpoint, early_stopping, tf.keras.callbacks.TerminateOnNaN()],
            ).history
            validation_scores = np.asarray(history.get(MONITOR, ()))
            if not validation_scores.size or not np.isfinite(validation_scores).all():
                raise ValueError(f"Training did not produce valid {MONITOR} values")
            model.load_weights(str(staging / "best_weights.h5"))
            prediction = model.predict(test, verbose=0).astype(np.float64) * scale + center
            output = frames["test"]
            actual = output.loc[:, list(COMPONENTS)].to_numpy(dtype=np.float64)
            if prediction.shape != actual.shape or not np.isfinite(prediction).all():
                raise ValueError("Unexpected test predictions")

            forecasts = pd.DataFrame({"datetime": output["datetime"], "fold": run.fold, "seed": run.seed})
            for index, name in enumerate(COMPONENTS):
                forecasts[f"true_{name}"] = actual[:, index]
                forecasts[f"pred_{name}"] = prediction[:, index]
            forecasts.to_csv(staging / "predictions.csv", index=False)
            pd.DataFrame(history).rename_axis("epoch_index").to_csv(staging / "history.csv")

            errors = np.abs(actual - prediction) * 10000.0
            write_json(staging / "metrics.json", {
                "samples": len(output),
                "epochs_run": len(validation_scores),
                "best_epoch": int(validation_scores.argmin()) + 1,
                "best_validation_ohlc_mae_pips": float(validation_scores.min()),
                "initial_weights_sha256": initial_weights.hexdigest(),
                "mae_ohlc_pips": float(errors.mean()),
                "mae_hlc_pips": float(errors[:, 1:].mean()),
                "mae_by_component_pips": dict(zip(COMPONENTS, errors.mean(axis=0).tolist())),
            })
            write_json(staging / "manifest.json", {
                "protocol": manifest,
                "output_sha256": {path.name: fingerprint(path) for path in sorted(staging.iterdir())},
            })
            staging.rename(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", required=True, choices=("smoke", "pilot", "full"))
    parser.add_argument("--execute", action="store_true", help="Train models. Otherwise print the run plan.")
    parser.add_argument("--resume", action="store_true", help="Reuse completed runs with matching manifests.")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="gpu")
    args = parser.parse_args()

    verify_schedule()
    smoke = args.scope == "smoke"
    runs = select_runs(args.scope)
    print(f"{args.scope}: {len(runs)} runs ({args.device})", flush=True)
    for run in runs:
        print(run.output_dir(smoke).relative_to(ROOT))
    if not args.execute:
        return
    if args.resume is False:
        existing = next((r.output_dir(smoke) for r in runs if r.output_dir(smoke).exists()), None)
        if existing is not None:
            raise FileExistsError(f"Result already exists: {existing}; use --resume")

    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import numpy as np
    import pandas as pd
    import tensorflow as tf

    tf.config.experimental.enable_op_determinism()
    gpus = tf.config.list_physical_devices("GPU")
    if args.device == "gpu" and not gpus:
        raise RuntimeError("No TensorFlow GPU detected. Use the conda GPU environment or explicitly select --device cpu.")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    device = "/GPU:0" if args.device == "gpu" else "/CPU:0"
    sys.path.insert(0, str(ROOT))
    modules = {architecture: importlib.import_module(IMPLEMENTATIONS[architecture])
               for architecture in sorted({run.architecture for run in runs})}
    for run in runs:
        target = run.output_dir(smoke)
        legacy = modules[run.architecture]
        config, hp = training_params(run, legacy, smoke)
        manifest = make_manifest(run, hp, config, legacy, tf, np, pd, smoke, device)
        if check_completed(target, manifest, args.resume):
            continue
        frames = read_split(run, pd, np)
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Training {target.relative_to(ROOT)}", flush=True)
        train_one(run, legacy, hp, frames, manifest, target, tf, np, pd, device)
    print(f"Completed {args.scope}: {len(runs)} runs", flush=True)


if __name__ == "__main__":
    main()
