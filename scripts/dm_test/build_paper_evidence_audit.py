from __future__ import annotations

import csv
import math
import random
from pathlib import Path
from statistics import stdev


ROOT = Path(r"C:\KERJA\riseteu_tvt02")
OUTPUT_DIR = ROOT / "results" / "dm_test" / "paper_evidence"
REPORT_PATH = (
    ROOT
    / "bukuThesis"
    / "JournalJTIIK"
    / "Paper_JTIIK_FLF_LSTM_BiLSTM_EURUSD_bukti_tambahan.md"
)
PIP_FACTOR = 10000.0
FOLDS = (19, 20, 21)
COMPONENTS = ("open", "high", "low", "close")
MODELS = ("persistence", "arima", "flf_lstm", "flf_bilstm")
MODEL_LABELS = {
    "persistence": "Persistence",
    "arima": "ARIMA",
    "flf_lstm": "FLF-LSTM",
    "flf_bilstm": "FLF-BiLSTM",
}
BOOTSTRAP_REPETITIONS = 10000
BOOTSTRAP_SEED = 20260715

CONFIG = {
    "h4": {
        "dm_input": ROOT / "results" / "dm_test" / "h4" / "dm_input_h4_fold19_21.csv",
        "split_root": ROOT / "results" / "splits" / "tvt_v02" / "h4",
    },
    "d1": {
        "dm_input": ROOT / "results" / "dm_test" / "d1" / "dm_input_d1_fold19_21.csv",
        "split_root": ROOT / "results" / "splits" / "tvt_v02" / "d1",
    },
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("Cannot calculate mean of an empty list")
    return sum(values) / len(values)


def quantile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("Cannot calculate quantile of an empty list")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def normal_two_sided_p_value(statistic: float) -> float:
    return math.erfc(abs(statistic) / math.sqrt(2.0))


def beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Evaluate the continued fraction used by the regularized beta function."""
    max_iterations = 200
    epsilon = 3.0e-14
    floor = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < floor:
        d = floor
    d = 1.0 / d
    result = d

    for iteration in range(1, max_iterations + 1):
        doubled = 2 * iteration
        coefficient = iteration * (b - iteration) * x / ((qam + doubled) * (a + doubled))
        d = 1.0 + coefficient * d
        if abs(d) < floor:
            d = floor
        c = 1.0 + coefficient / c
        if abs(c) < floor:
            c = floor
        d = 1.0 / d
        result *= d * c

        coefficient = -(a + iteration) * (qab + iteration) * x / (
            (a + doubled) * (qap + doubled)
        )
        d = 1.0 + coefficient * d
        if abs(d) < floor:
            d = floor
        c = 1.0 + coefficient / c
        if abs(c) < floor:
            c = floor
        d = 1.0 / d
        delta = d * c
        result *= delta
        if abs(delta - 1.0) < epsilon:
            return result

    raise RuntimeError("Regularized beta function did not converge")


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if not 0.0 <= x <= 1.0:
        raise ValueError("x must be in [0, 1]")
    if x in (0.0, 1.0):
        return x
    log_term = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    front = math.exp(log_term)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * beta_continued_fraction(a, b, x) / a
    return 1.0 - front * beta_continued_fraction(b, a, 1.0 - x) / b


def student_t_two_sided_p_value(statistic: float, degrees_of_freedom: int) -> float:
    if degrees_of_freedom <= 0:
        raise ValueError("degrees_of_freedom must be positive")
    x = degrees_of_freedom / (degrees_of_freedom + statistic * statistic)
    return regularized_incomplete_beta(degrees_of_freedom / 2.0, 0.5, x)


def newey_west_long_run_variance(
    differentials: list[float], fold_ids: list[int], max_lag: int
) -> float:
    sample_size = len(differentials)
    average = mean(differentials)
    centered = [value - average for value in differentials]
    variance = sum(value * value for value in centered) / sample_size

    for lag in range(1, max_lag + 1):
        covariance_sum = 0.0
        for index in range(lag, sample_size):
            if fold_ids[index] == fold_ids[index - lag]:
                covariance_sum += centered[index] * centered[index - lag]
        autocovariance = covariance_sum / sample_size
        weight = 1.0 - lag / (max_lag + 1.0)
        variance += 2.0 * weight * autocovariance
    return variance


def dm_result(differentials: list[float], fold_ids: list[int], lag: int) -> dict[str, float]:
    sample_size = len(differentials)
    mean_difference = mean(differentials)
    long_run_variance = newey_west_long_run_variance(differentials, fold_ids, lag)
    standard_error = math.sqrt(long_run_variance / sample_size) if long_run_variance > 0.0 else 0.0
    if standard_error == 0.0:
        statistic = math.copysign(math.inf, mean_difference) if mean_difference else 0.0
    else:
        statistic = mean_difference / standard_error

    # Harvey-Leybourne-Newbold correction for a one-step forecast horizon (h=1).
    hln_factor = math.sqrt((sample_size - 1.0) / sample_size)
    hln_statistic = statistic * hln_factor
    return {
        "mean_difference": mean_difference,
        "dm_statistic": statistic,
        "dm_p_normal": normal_two_sided_p_value(statistic),
        "hln_statistic": hln_statistic,
        "hln_p_student_t": student_t_two_sided_p_value(hln_statistic, sample_size - 1),
    }


def add_persistence_predictions(
    timeframe: str, rows: list[dict[str, str]], split_root: Path
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    rows_by_fold = {fold: [row for row in rows if int(row["fold"]) == fold] for fold in FOLDS}

    for fold in FOLDS:
        combined = read_csv(split_root / f"fold{fold}" / "combined.csv")
        index_by_timestamp = {row["datetime"]: index for index, row in enumerate(combined)}
        train_core = [row for row in combined if row["segment"] == "train_core"]
        if len(train_core) < 2:
            raise ValueError(f"{timeframe} fold {fold}: insufficient training_core for MASE scale")
        mase_scale = mean(
            [
                abs(float(current[component]) - float(previous[component])) * PIP_FACTOR
                for previous, current in zip(train_core, train_core[1:])
                for component in COMPONENTS
            ]
        )
        for source_row in rows_by_fold[fold]:
            row: dict[str, object] = dict(source_row)
            timestamp = source_row["timestamp"]
            if timestamp not in index_by_timestamp:
                raise ValueError(f"{timeframe} fold {fold}: timestamp not found: {timestamp}")
            current_index = index_by_timestamp[timestamp]
            if current_index == 0:
                raise ValueError(f"{timeframe} fold {fold}: no prior value for {timestamp}")
            current = combined[current_index]
            previous = combined[current_index - 1]
            component_errors: list[float] = []
            for component in COMPONENTS:
                true_value = float(source_row[f"true_{component}"])
                if abs(float(current[component]) - true_value) > 1e-8:
                    raise ValueError(
                        f"{timeframe} fold {fold}: true value mismatch for {timestamp} {component}"
                    )
                prediction = float(previous[component])
                error = (prediction - true_value) * PIP_FACTOR
                row[f"persistence_pred_{component}"] = prediction
                row[f"persistence_error_{component}_pips"] = error
                row[f"persistence_abs_error_{component}_pips"] = abs(error)
                component_errors.append(abs(error))
            row["persistence_avg_abs_error_ohlc_pips"] = mean(component_errors)
            row["persistence_avg_abs_error_hlc_pips"] = mean(component_errors[1:])
            row["mase_scale_training_core_ohlc_pips"] = mase_scale
            output.append(row)
    return output


def build_fold_metrics(timeframe: str, rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for model in MODELS:
        for fold in FOLDS:
            selected = [row for row in rows if int(row["fold"]) == fold]
            component_mae = {
                component: mean(
                    [float(row[f"{model}_abs_error_{component}_pips"]) for row in selected]
                )
                for component in COMPONENTS
            }
            output.append(
                {
                    "timeframe": timeframe,
                    "model": model,
                    "fold": fold,
                    "sample_size": len(selected),
                    **{f"mae_{component}_pips": component_mae[component] for component in COMPONENTS},
                    "mae_avg_ohlc_pips": mean(list(component_mae.values())),
                }
            )
    return output


def build_metric_summary(
    timeframe: str,
    rows: list[dict[str, object]],
    fold_metrics: list[dict[str, object]],
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    persistence_mae = mean(
        [float(row["persistence_avg_abs_error_ohlc_pips"]) for row in rows]
    )
    for model in MODELS:
        selected_folds = [row for row in fold_metrics if row["model"] == model]
        fold_mae = [float(row["mae_avg_ohlc_pips"]) for row in selected_folds]
        pooled_mae = mean([float(row[f"{model}_avg_abs_error_ohlc_pips"]) for row in rows])
        component_mae = {
            component: mean(
                [float(row[f"{model}_abs_error_{component}_pips"]) for row in rows]
            )
            for component in COMPONENTS
        }
        output.append(
            {
                "timeframe": timeframe,
                "model": model,
                "sample_size": len(rows),
                **{f"pooled_mae_{component}_pips": component_mae[component] for component in COMPONENTS},
                "pooled_mae_avg_ohlc_pips": pooled_mae,
                "pooled_mase_ohlc": mean(
                    [
                        float(row[f"{model}_avg_abs_error_ohlc_pips"])
                        / float(row["mase_scale_training_core_ohlc_pips"])
                        for row in rows
                    ]
                ),
                "unweighted_fold_mean_mae_avg_ohlc_pips": mean(fold_mae),
                "fold_sd_mae_avg_ohlc_pips": stdev(fold_mae),
                "pooled_minus_unweighted_fold_mean_pips": pooled_mae - mean(fold_mae),
                "improvement_vs_persistence_pct": (persistence_mae - pooled_mae)
                / persistence_mae
                * 100.0,
            }
        )
    return output


def coherence_counts(selected: list[dict[str, object]], model: str) -> dict[str, int]:
    counts = {
        "high_lt_low": 0,
        "open_gt_high": 0,
        "open_lt_low": 0,
        "close_gt_high": 0,
        "close_lt_low": 0,
        "invalid_candles": 0,
    }
    for row in selected:
        open_ = float(row[f"{model}_pred_open"])
        high = float(row[f"{model}_pred_high"])
        low = float(row[f"{model}_pred_low"])
        close = float(row[f"{model}_pred_close"])
        flags = {
            "high_lt_low": high < low,
            "open_gt_high": open_ > high,
            "open_lt_low": open_ < low,
            "close_gt_high": close > high,
            "close_lt_low": close < low,
        }
        for name, flag in flags.items():
            counts[name] += int(flag)
        counts["invalid_candles"] += int(any(flags.values()))
    return counts


def build_coherence_audit(timeframe: str, rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for model in MODELS:
        for fold_label, selected in [
            *((str(fold), [row for row in rows if int(row["fold"]) == fold]) for fold in FOLDS),
            ("all", rows),
        ]:
            counts = coherence_counts(selected, model)
            output.append(
                {
                    "timeframe": timeframe,
                    "model": model,
                    "fold": fold_label,
                    "sample_size": len(selected),
                    **counts,
                    "invalid_candles_pct": counts["invalid_candles"] / len(selected) * 100.0,
                }
            )
    return output


def build_structure_audit(timeframe: str, rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for model in MODELS:
        range_errors: list[float] = []
        range_biases: list[float] = []
        body_errors: list[float] = []
        upper_wick_errors: list[float] = []
        lower_wick_errors: list[float] = []
        for row in rows:
            true_open = float(row["true_open"])
            true_high = float(row["true_high"])
            true_low = float(row["true_low"])
            true_close = float(row["true_close"])
            pred_open = float(row[f"{model}_pred_open"])
            pred_high = float(row[f"{model}_pred_high"])
            pred_low = float(row[f"{model}_pred_low"])
            pred_close = float(row[f"{model}_pred_close"])

            true_range = true_high - true_low
            pred_range = pred_high - pred_low
            true_body = abs(true_close - true_open)
            pred_body = abs(pred_close - pred_open)
            true_upper_wick = true_high - max(true_open, true_close)
            pred_upper_wick = pred_high - max(pred_open, pred_close)
            true_lower_wick = min(true_open, true_close) - true_low
            pred_lower_wick = min(pred_open, pred_close) - pred_low

            range_errors.append(abs(pred_range - true_range) * PIP_FACTOR)
            range_biases.append((pred_range - true_range) * PIP_FACTOR)
            body_errors.append(abs(pred_body - true_body) * PIP_FACTOR)
            upper_wick_errors.append(abs(pred_upper_wick - true_upper_wick) * PIP_FACTOR)
            lower_wick_errors.append(abs(pred_lower_wick - true_lower_wick) * PIP_FACTOR)

        output.append(
            {
                "timeframe": timeframe,
                "model": model,
                "sample_size": len(rows),
                "mae_range_high_low_pips": mean(range_errors),
                "bias_predicted_range_pips": mean(range_biases),
                "mae_body_abs_close_open_pips": mean(body_errors),
                "mae_upper_wick_pips": mean(upper_wick_errors),
                "mae_lower_wick_pips": mean(lower_wick_errors),
            }
        )
    return output


def circular_block_bootstrap_ci(
    differentials_by_fold: list[list[float]], block_length: int, seed: int
) -> tuple[float, float]:
    rng = random.Random(seed)
    bootstrap_means: list[float] = []
    for _ in range(BOOTSTRAP_REPETITIONS):
        sample: list[float] = []
        for fold_values in differentials_by_fold:
            fold_sample: list[float] = []
            while len(fold_sample) < len(fold_values):
                start = rng.randrange(len(fold_values))
                fold_sample.extend(
                    fold_values[(start + offset) % len(fold_values)]
                    for offset in range(block_length)
                )
            sample.extend(fold_sample[: len(fold_values)])
        bootstrap_means.append(mean(sample))
    return quantile(bootstrap_means, 0.025), quantile(bootstrap_means, 0.975)


def holm_adjust(rows: list[dict[str, object]], p_key: str, output_key: str) -> None:
    ordered = sorted(rows, key=lambda row: float(row[p_key]))
    previous = 0.0
    total = len(ordered)
    for rank, row in enumerate(ordered):
        adjusted = min(1.0, (total - rank) * float(row[p_key]))
        adjusted = max(previous, adjusted)
        row[output_key] = adjusted
        previous = adjusted


def build_dm_robustness(timeframe: str, rows: list[dict[str, object]]) -> list[dict[str, object]]:
    fold_ids = [int(row["fold"]) for row in rows]
    sample_size = len(rows)
    auto_lag = max(1, math.floor(sample_size ** (1.0 / 3.0)))
    output: list[dict[str, object]] = []
    pair_index = 0

    for model_a_index, model_a in enumerate(MODELS):
        for model_b in MODELS[model_a_index + 1 :]:
            pair_index += 1
            loss_a = [float(row[f"{model_a}_avg_abs_error_ohlc_pips"]) for row in rows]
            loss_b = [float(row[f"{model_b}_avg_abs_error_ohlc_pips"]) for row in rows]
            differentials = [a - b for a, b in zip(loss_a, loss_b)]
            by_fold = [
                [difference for difference, fold_id in zip(differentials, fold_ids) if fold_id == fold]
                for fold in FOLDS
            ]
            low_ci, high_ci = circular_block_bootstrap_ci(
                by_fold,
                auto_lag,
                BOOTSTRAP_SEED + (1000 if timeframe == "d1" else 0) + pair_index,
            )
            auto_result = dm_result(differentials, fold_ids, auto_lag)
            sensitivity = []
            for lag in sorted({1, auto_lag, auto_lag * 2}):
                result = dm_result(differentials, fold_ids, lag)
                sensitivity.append(
                    f"lag{lag}:HLN={result['hln_statistic']:.4f},p={result['hln_p_student_t']:.6g}"
                )
            output.append(
                {
                    "timeframe": timeframe,
                    "model_a": model_a,
                    "model_b": model_b,
                    "sample_size": sample_size,
                    "hac_auto_lag": auto_lag,
                    "mean_loss_model_a_pips": mean(loss_a),
                    "mean_loss_model_b_pips": mean(loss_b),
                    "mean_difference_a_minus_b_pips": auto_result["mean_difference"],
                    "winner_lower_mean_loss": model_b
                    if auto_result["mean_difference"] > 0
                    else model_a,
                    "dm_statistic": auto_result["dm_statistic"],
                    "dm_p_normal": auto_result["dm_p_normal"],
                    "hln_statistic": auto_result["hln_statistic"],
                    "hln_p_student_t": auto_result["hln_p_student_t"],
                    "bootstrap_block_length": auto_lag,
                    "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
                    "mean_difference_bootstrap_ci95_low": low_ci,
                    "mean_difference_bootstrap_ci95_high": high_ci,
                    "bootstrap_ci_excludes_zero": low_ci > 0.0 or high_ci < 0.0,
                    "hac_lag_sensitivity": " | ".join(sensitivity),
                }
            )
    holm_adjust(output, "hln_p_student_t", "hln_p_holm_6_pairs")
    return output


def build_shock_audit(timeframe: str, rows: list[dict[str, object]]) -> list[dict[str, object]]:
    ranges = [
        (float(row["true_high"]) - float(row["true_low"])) * PIP_FACTOR for row in rows
    ]
    threshold = quantile(ranges, 0.9)
    shock_indices = {index for index, value in enumerate(ranges) if value >= threshold}
    output: list[dict[str, object]] = []
    for model in MODELS:
        shock_errors = [
            float(row[f"{model}_avg_abs_error_ohlc_pips"])
            for index, row in enumerate(rows)
            if index in shock_indices
        ]
        regular_errors = [
            float(row[f"{model}_avg_abs_error_ohlc_pips"])
            for index, row in enumerate(rows)
            if index not in shock_indices
        ]
        shock_predicted_ranges = [
            (
                float(row[f"{model}_pred_high"])
                - float(row[f"{model}_pred_low"])
            )
            * PIP_FACTOR
            for index, row in enumerate(rows)
            if index in shock_indices
        ]
        shock_actual_ranges = [ranges[index] for index in sorted(shock_indices)]
        output.append(
            {
                "timeframe": timeframe,
                "model": model,
                "shock_definition": "actual_range_at_or_above_p90",
                "range_p90_threshold_pips": threshold,
                "shock_sample_size": len(shock_errors),
                "nonshock_sample_size": len(regular_errors),
                "shock_mae_avg_ohlc_pips": mean(shock_errors),
                "nonshock_mae_avg_ohlc_pips": mean(regular_errors),
                "shock_to_nonshock_mae_ratio": mean(shock_errors) / mean(regular_errors),
                "shock_mean_predicted_range_pips": mean(shock_predicted_ranges),
                "shock_mean_actual_range_pips": mean(shock_actual_ranges),
                "shock_predicted_to_actual_range_ratio": mean(shock_predicted_ranges)
                / mean(shock_actual_ranges),
            }
        )
    return output


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def build_report(
    metric_summary: list[dict[str, object]],
    coherence: list[dict[str, object]],
    structure: list[dict[str, object]],
    dm_results: list[dict[str, object]],
    shock_results: list[dict[str, object]],
) -> str:
    sections = [
        "# Bukti Tambahan untuk Revisi Paper JTIIK",
        "",
        "Tanggal audit: 15 Juli 2026",
        "",
        "Audit ini memakai prediksi out-of-sample fold 19-21 yang sama dengan draft paper. "
        "Tidak ada model yang dilatih ulang. Baseline persistence memakai prediksi satu langkah "
        "`y_hat(t) = y(t-1)` secara terpisah untuk Open, High, Low, dan Close; nilai sebelum "
        "baris test pertama diambil dari baris validasi terakhir pada fold yang sama.",
        "",
        "## 1. Persistence Baseline dan Konsistensi Agregasi MAE",
        "",
    ]

    for timeframe in ("h4", "d1"):
        selected = [row for row in metric_summary if row["timeframe"] == timeframe]
        sections.extend(
            [
                f"### {timeframe.upper()}",
                "",
                markdown_table(
                    ["Model", "N", "Pooled MAE", "MASE", "Mean fold +/- SD", "vs Persistence"],
                    [
                        [
                            MODEL_LABELS[str(row["model"])],
                            str(row["sample_size"]),
                            f"{float(row['pooled_mae_avg_ohlc_pips']):.3f}",
                            f"{float(row['pooled_mase_ohlc']):.3f}",
                            f"{float(row['unweighted_fold_mean_mae_avg_ohlc_pips']):.3f} +/- "
                            f"{float(row['fold_sd_mae_avg_ohlc_pips']):.3f}",
                            f"{float(row['improvement_vs_persistence_pct']):+.2f}%",
                        ]
                        for row in selected
                    ],
                ),
                "",
            ]
        )

    sections.extend(
        [
            "`Pooled MAE` adalah rerata seluruh error timestamp. `MASE` menggunakan penyebut "
            "rerata perubahan absolut OHLC satu langkah pada training core masing-masing fold; "
            "nilai di bawah satu berarti lebih baik daripada skala baseline persistence in-sample. "
            "`Mean fold +/- SD` "
            "adalah rerata tak berbobot dari tiga MAE fold dan sample standard deviation antar-fold. "
            "Keduanya sengaja dilaporkan terpisah karena ukuran fold tidak identik.",
            "",
            "## 2. Audit Candle Coherence Semua Model",
            "",
        ]
    )
    coherence_all = [row for row in coherence if row["fold"] == "all"]
    sections.append(
        markdown_table(
            ["Timeframe", "Model", "Invalid/N", "Invalid (%)"],
            [
                [
                    str(row["timeframe"]).upper(),
                    MODEL_LABELS[str(row["model"])],
                    f"{row['invalid_candles']}/{row['sample_size']}",
                    f"{float(row['invalid_candles_pct']):.2f}%",
                ]
                for row in coherence_all
            ],
        )
    )
    sections.extend(
        [
            "",
            "Candle dinyatakan invalid jika sedikitnya satu kondisi terjadi: `High < Low`, "
            "`Open > High`, `Open < Low`, `Close > High`, atau `Close < Low`. CSV audit menyimpan "
            "rincian setiap jenis pelanggaran dan setiap fold.",
            "",
            markdown_table(
                [
                    "Timeframe",
                    "Model",
                    "MAE range",
                    "Bias range",
                    "MAE body",
                    "MAE upper wick",
                    "MAE lower wick",
                ],
                [
                    [
                        str(row["timeframe"]).upper(),
                        MODEL_LABELS[str(row["model"])],
                        f"{float(row['mae_range_high_low_pips']):.3f}",
                        f"{float(row['bias_predicted_range_pips']):+.3f}",
                        f"{float(row['mae_body_abs_close_open_pips']):.3f}",
                        f"{float(row['mae_upper_wick_pips']):.3f}",
                        f"{float(row['mae_lower_wick_pips']):.3f}",
                    ]
                    for row in structure
                ],
            ),
            "",
            "Semua metrik struktur dinyatakan dalam pips. Bias range negatif berarti rentang "
            "prediksi rata-rata lebih sempit daripada rentang aktual.",
            "",
            "## 3. Pemeriksaan Ketahanan Uji DM pada MAE Gabungan OHLC",
            "",
        ]
    )
    for timeframe in ("h4", "d1"):
        selected = [row for row in dm_results if row["timeframe"] == timeframe]
        sections.extend(
            [
                f"### {timeframe.upper()}",
                "",
                markdown_table(
                    ["Perbandingan", "Selisih A-B", "HLN p", "Holm p", "Bootstrap CI 95%"],
                    [
                        [
                            f"{MODEL_LABELS[str(row['model_a'])]} vs {MODEL_LABELS[str(row['model_b'])]}",
                            f"{float(row['mean_difference_a_minus_b_pips']):+.3f}",
                            f"{float(row['hln_p_student_t']):.3g}",
                            f"{float(row['hln_p_holm_6_pairs']):.3g}",
                            f"[{float(row['mean_difference_bootstrap_ci95_low']):+.3f}, "
                            f"{float(row['mean_difference_bootstrap_ci95_high']):+.3f}]",
                        ]
                        for row in selected
                    ],
                ),
                "",
            ]
        )
    sections.extend(
        [
            "Selisih positif berarti model B memiliki loss lebih rendah. Statistik memakai "
            "Newey-West HAC yang tidak menyeberangi batas fold, koreksi "
            "Harvey-Leybourne-Newbold untuk horizon satu langkah, distribusi Student-t, dan koreksi "
            "Holm atas enam pasangan per timeframe. Interval kepercayaan memakai 10.000 circular "
            "moving-block bootstrap di dalam masing-masing fold. CSV juga memuat sensitivitas lag "
            "`1`, `auto`, dan `2 x auto`.",
            "",
            "## 4. Audit Shock Candle Kuantitatif",
            "",
        ]
    )
    sections.append(
        markdown_table(
            [
                "Timeframe",
                "Model",
                "Ambang range P90",
                "N shock",
                "MAE shock",
                "MAE non-shock",
                "Rasio error",
                "Pred/actual range",
            ],
            [
                [
                    str(row["timeframe"]).upper(),
                    MODEL_LABELS[str(row["model"])],
                    f"{float(row['range_p90_threshold_pips']):.2f}",
                    str(row["shock_sample_size"]),
                    f"{float(row['shock_mae_avg_ohlc_pips']):.3f}",
                    f"{float(row['nonshock_mae_avg_ohlc_pips']):.3f}",
                    f"{float(row['shock_to_nonshock_mae_ratio']):.2f}x",
                    f"{float(row['shock_predicted_to_actual_range_ratio']):.2f}x",
                ]
                for row in shock_results
            ],
        )
    )
    sections.extend(
        [
            "",
            "Shock didefinisikan sebelum melihat error model, yaitu candle aktual dengan range "
            "`High-Low` pada atau di atas persentil ke-90 di seluruh sampel evaluasi timeframe.",
            "",
            "Rasio predicted/actual range di bawah satu menunjukkan bahwa model rata-rata "
            "meremehkan rentang candle pada regime shock.",
            "",
            "## 5. Audit Implementasi FLF dan Tuning",
            "",
            "### Kesesuaian Formula dan Kode",
            "",
            "Persamaan komponen alpha, beta, dan gamma pada draft konsisten dengan fungsi "
            "`make_flf_loss` di implementasi LSTM dan BiLSTM. Ada satu koreksi normalisasi: kode "
            "menjumlahkan empat komponen kuadrat, membaginya dengan empat, kemudian merata-ratakan "
            "observasi. Agar identik dengan kode, Persamaan (6) harus ditulis sebagai "
            "`L_FLF = (1/(4n)) sum_i [(alpha_O-gamma)^2 + (alpha_C-gamma)^2 + "
            "(alpha_H-beta)^2 + (alpha_L-beta)^2]`. Faktor konstan ini tidak mengubah titik minimum "
            "objektif, tetapi tetap harus sama antara naskah dan implementasi.",
            "",
            "Artikel asli Ahmed et al. menetapkan `lambda=0,9` dan `sigma=0,1`. Penelitian ini "
            "mempertahankan struktur FLF, tetapi memilih lambda dan sigma sebagai hiperparameter "
            "pada fold tuning. Naskah perlu menyebutnya sebagai adaptasi dari FLF asli, bukan nilai "
            "tetap dari artikel sumber.",
            "",
            "Sumber primer: [accepted manuscript Ahmed et al. (2020)]"
            "(https://e-space.mmu.ac.uk/626697/7/FLF-LSTM%20-%20A%20novel%20prediction%20system%20using%20Forex%20Loss%20Function%20e.pdf) "
            "dan [repositori kode penulis](https://github.com/slab-itu/forex_flf_lstm).",
            "",
            "### Konfigurasi Final yang Terverifikasi",
            "",
            markdown_table(
                [
                    "Timeframe",
                    "Model",
                    "Window",
                    "Unit",
                    "Aktivasi",
                    "LR",
                    "Epoch",
                    "Batch",
                    "lambda",
                    "sigma",
                    "L2",
                    "Seed",
                ],
                [
                    ["H4", "FLF-LSTM", "10", "256", "relu", "0.0009", "60", "96", "0.8", "0.1", "0", "42"],
                    ["H4", "FLF-BiLSTM", "12", "256", "tanh", "0.0003", "50", "128", "0.8", "0.15", "0", "42"],
                    ["D1", "FLF-LSTM", "4", "128", "relu", "0.0009", "60", "96", "0.8", "0.1", "1e-5", "42"],
                    ["D1", "FLF-BiLSTM", "4", "256", "relu", "0.0007", "50", "32", "1.0", "0.05", "0", "42"],
                ],
            ),
            "",
            "Tuning menggunakan fold 13-18 dan dilakukan secara sekuensial per tahap, bukan "
            "full joint grid search. Setiap tahap menyapu satu kelompok parameter, memilih rerata "
            "MAE OHLC terendah pada enam fold tuning, lalu membawa incumbent lama jika kandidat "
            "tahap baru tidak lebih baik (`carry_forward`). Urutan utama adalah window, unit, "
            "aktivasi/learning rate, lambda/sigma, batch, dan batas epoch; D1 menambahkan pemeriksaan "
            "regularisasi. Prosedur ini harus ditulis eksplisit agar ruang pencarian dan aturan "
            "seleksi dapat direplikasi.",
            "",
            markdown_table(
                ["Timeframe", "Model", "Ruang Kandidat per Tahap"],
                [
                    [
                        "H4",
                        "FLF-LSTM",
                        "w={10,12,14}; unit={224,256}; lr={5e-4,7e-4,9e-4}; "
                        "(lambda,sigma)={(0.8,0.15),(0.9,0.1),(0.8,0.1)}; "
                        "batch={96,128}; epoch={40,50,60}",
                    ],
                    [
                        "H4",
                        "FLF-BiLSTM",
                        "w={12,16,20}; unit={128,200,256}; "
                        "(act,lr)={(tanh,1e-4),(tanh,3e-4),(relu,3e-4),(relu,5e-4),(relu,7e-4)}; "
                        "(lambda,sigma)={(0.8,0.15),(0.9,0.1),(1.0,0.05)}; "
                        "batch={64,128}; epoch={30,39,50}",
                    ],
                    [
                        "D1",
                        "FLF-LSTM",
                        "w={4,6,8,12}; unit={128,192,256}; lr={5e-4,7e-4,9e-4}; "
                        "(lambda,sigma)={(0.7,0.1),(0.8,0.1),(0.8,0.15),(0.9,0.1)}; "
                        "batch={64,96,128}; epoch={30,40,50,60}; reg={none,dropout0.05,L2=1e-5}",
                    ],
                    [
                        "D1",
                        "FLF-BiLSTM",
                        "w={4,6,8,12}; unit={96,128,192} plus incumbent 256; "
                        "lr={3e-4,5e-4,7e-4}; "
                        "(lambda,sigma)={(0.8,0.15),(0.9,0.1),(1.0,0.05)}; "
                        "batch={32,64,96}; epoch={30,40,50}; reg={none,dropout0.05,L2=1e-5}",
                    ],
                ],
            ),
            "",
            "Semua konfigurasi final menggunakan seed tunggal `42`. Fungsi eksperimen mengatur "
            "seed Python, NumPy, dan TensorFlow sebelum training, tetapi belum ada replikasi "
            "multi-seed. Keterulangan komputasional dengan satu seed sudah diterapkan, sedangkan "
            "ketahanan terhadap inisialisasi belum dievaluasi.",
            "",
            "## 6. Kalimat Siap Masuk Paper",
            "",
            "**Baseline dan agregasi.** Sebagai pembanding sederhana, penelitian menambahkan "
            "persistence satu langkah yang menggunakan vektor OHLC pada waktu sebelumnya. Kinerja "
            "utama dilaporkan sebagai pooled MAE pada seluruh timestamp, sedangkan variasi "
            "antar-fold disajikan sebagai rerata dan simpangan baku MAE dari tiga fold evaluasi. "
            "Pemisahan ini mencegah pencampuran estimand karena jumlah observasi tiap fold tidak sama.",
            "",
            "**Candle coherence.** Validitas struktur candle diaudit pada semua model menggunakan "
            "lima aturan urutan OHLC. Jumlah candle invalid dilaporkan sebagai frekuensi dan "
            "persentase sehingga manfaat struktural FLF dapat dinilai langsung bersama galat "
            "prediksi titik.",
            "",
            "**Uji statistik.** Ketahanan hasil perbandingan loss diperiksa dengan DM-HLN "
            "ber-variansi HAC, "
            "koreksi Holm, sensitivitas bandwidth, dan circular moving-block bootstrap di dalam fold. "
            "Kesimpulan dianggap kuat hanya jika arah selisih loss stabil dan interval bootstrap "
            "tidak mencakup nol.",
            "",
            "## 7. Batas yang Masih Memerlukan Retraining",
            "",
            "Audit ini belum dapat mengisolasi kontribusi FLF atau mengevaluasi ketahanan "
            "terhadap seed acak. Dua bukti tersebut memerlukan eksperimen tambahan: "
            "(1) LSTM dan BiLSTM dengan arsitektur serta protokol sama tetapi loss MAE/MSE, dan "
            "(2) pengulangan beberapa seed untuk setiap konfigurasi final. Klaim paper sebaiknya "
            "dibatasi pada perbandingan model-konfigurasi yang diuji sampai eksperimen itu tersedia.",
            "",
            "## 8. Artefak Reproduksi",
            "",
            "- `results/dm_test/paper_evidence/paper_evidence_metrics.csv`",
            "- `results/dm_test/paper_evidence/paper_evidence_fold_metrics.csv`",
            "- `results/dm_test/paper_evidence/paper_evidence_coherence.csv`",
            "- `results/dm_test/paper_evidence/paper_evidence_structure.csv`",
            "- `results/dm_test/paper_evidence/paper_evidence_dm_robustness.csv`",
            "- `results/dm_test/paper_evidence/paper_evidence_shock.csv`",
            "- `results/dm_test/paper_evidence/paper_evidence_rows_h4.csv`",
            "- `results/dm_test/paper_evidence/paper_evidence_rows_d1.csv`",
            "- `scripts/dm_test/build_paper_evidence_audit.py`",
            "",
        ]
    )
    return "\n".join(sections)


def main() -> None:
    all_metric_summary: list[dict[str, object]] = []
    all_fold_metrics: list[dict[str, object]] = []
    all_coherence: list[dict[str, object]] = []
    all_structure: list[dict[str, object]] = []
    all_dm_results: list[dict[str, object]] = []
    all_shock_results: list[dict[str, object]] = []

    for timeframe, config in CONFIG.items():
        source_rows = read_csv(config["dm_input"])
        rows = add_persistence_predictions(timeframe, source_rows, config["split_root"])
        fold_metrics = build_fold_metrics(timeframe, rows)
        metric_summary = build_metric_summary(timeframe, rows, fold_metrics)
        coherence = build_coherence_audit(timeframe, rows)
        structure = build_structure_audit(timeframe, rows)
        dm_results = build_dm_robustness(timeframe, rows)
        shock_results = build_shock_audit(timeframe, rows)

        write_csv(OUTPUT_DIR / f"paper_evidence_rows_{timeframe}.csv", rows)
        all_fold_metrics.extend(fold_metrics)
        all_metric_summary.extend(metric_summary)
        all_coherence.extend(coherence)
        all_structure.extend(structure)
        all_dm_results.extend(dm_results)
        all_shock_results.extend(shock_results)

    write_csv(OUTPUT_DIR / "paper_evidence_metrics.csv", all_metric_summary)
    write_csv(OUTPUT_DIR / "paper_evidence_fold_metrics.csv", all_fold_metrics)
    write_csv(OUTPUT_DIR / "paper_evidence_coherence.csv", all_coherence)
    write_csv(OUTPUT_DIR / "paper_evidence_structure.csv", all_structure)
    write_csv(OUTPUT_DIR / "paper_evidence_dm_robustness.csv", all_dm_results)
    write_csv(OUTPUT_DIR / "paper_evidence_shock.csv", all_shock_results)

    report = build_report(
        all_metric_summary,
        all_coherence,
        all_structure,
        all_dm_results,
        all_shock_results,
    )
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Wrote audit outputs to {OUTPUT_DIR}")
    print(f"Wrote report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
