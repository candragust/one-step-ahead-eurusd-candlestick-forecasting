# One-Step-Ahead EUR/USD Candlestick Forecasting with ARIMA and Forex Loss Function LSTM Variants

Companion code, study protocol, and aggregate results for the five-seed experiment reported in the revised manuscript. The study forecasts the next EUR/USD candle (Open, High, Low, Close) at four-hour (H4) and daily (D1) frequencies. It compares per-component ARIMA, three persistence benchmarks, and LSTM/BiLSTM trained with FLF or MSE under shared, historically selected hyperparameters. This package does not include the separate equal-budget retuning experiment or its results.

The submitted manuscript cites [repository snapshot `6f24cd5`](https://github.com/candragust/one-step-ahead-eurusd-candlestick-forecasting/tree/6f24cd55fd8b63fbd94922eede8a7902191b3557).

## Dataset

| File | Frequency | Rows excluding header | SHA-256 |
| --- | --- | ---: | --- |
| `EURUSD_H4_25Oct17.csv` | H4 | 12,128 | `4e78c2d33cf3c22da92e5186b4f8c5ac47cd71b99a453791ea23d1c39b3d8fa5` |
| `EURUSD_D1_25Oct17.csv` | D1 | 2,023 | `e7ce2e8c9b00435b6323929e1e2d3c4de85b562fafc5524281b5317192677026` |

The historical EUR/USD candles were obtained from FBS via MetaTrader 5. The original tab-separated files contain `datetime`, `Open`, `High`, `Low`, and `Close`, from 2018-01-02 to 2025-10-16. A verification export from `FBS-Real` on 2026-12-30 used Bid chart mode with five decimal places and matched every original timestamp and OHLC value. Six additional H4 bars and one additional D1 bar from that export were not used in the study.

Candle opening timestamps were kept in platform time, without UTC conversion or a separate daylight-saving adjustment. [FBS documents UTC+2 in winter and UTC+3 during daylight saving time](https://fbs.com/trading/trading-hours?lang=en). UTC+2 was observed at re-export; historical offsets were not verified for individual candles. Weekend and holiday gaps were retained without interpolation.

The file hashes above identify the study inputs. This repository provides the analysis code, fold schedules, and aggregate results. Questions about access to the underlying data and archived inputs may be directed to the corresponding author.

## Reproduction

Use Python 3.10 with `python -m pip install -r requirements.txt`. The neural environment recorded in the experiment was Python 3.10.20 and TensorFlow 2.10.1 on Windows with an NVIDIA GPU. H4 BiLSTM uses the generic GPU recurrent kernel on that setup; other configurations use the backend selected by TensorFlow. The ARIMA dependency pin is from the current local environment, not a verified version from the original ARIMA runs.

The four schedules under `protocol/tvt_v02/` contain timestamps and sample counts only. Folds 13-18 document the historical tuning period and folds 19-21 are used for evaluation. The neural experiment uses the four frozen configuration files without retuning. To regenerate splits, put authorized copies of the two exports at the repository root and run the following commands. Regeneration from the exact exports matched the archived evaluation split files byte-for-byte in the reference environment.

```powershell
python -B split_fold_data_tvt_v02.py --profile h4
python -B split_fold_data_tvt_v02.py --profile d1
```

The unit tests can run from a fresh clone without price data. Exact recomputation requires the study inputs in addition to the public repository: the generated splits, the two `results/dm_test/<timeframe>/dm_input_<timeframe>_fold19_21.csv` alignment tables, and the six archived ARIMA files `Arima/result/tvt_v02/<timeframe>_evaluation_last3/fold{19,20,21}_preds.csv`. Run from the repository root:

```powershell
python -B -m unittest discover -s scripts/jurnal
python -B scripts/jurnal/build_baselines_v1.py
python -B scripts/jurnal/analyze_jurnal_v4.py baseline
python -B scripts/jurnal/full_run_v1.py
python -B scripts/jurnal/full_run_v1.py --execute
python -B scripts/jurnal/analyze_jurnal_v4.py final
```

The first `full_run_v1.py` invocation checks inputs, target alignment and environment without fitting a model. On the reference Windows setup, activate `tf210_py310` first or prefix the neural commands with `conda run --no-capture-output -n tf210_py310` so TensorFlow can find the CUDA/cuDNN libraries. The `--execute` command trains 120 models (60 matched FLF/MSE pairs), using seeds `42`, `123`, `2024`, `177850`, and `692169`. `analyze_jurnal_v4.py final` requires all 120 verified runs and their generated checkpoints. It computes OHLC and HLC errors, coherence, opening-gap sensitivity, and the mean-loss DM-HLN sensitivity analysis. Original training outputs are not included in this package.

The baseline builder uses the archived ARIMA predictions so its results can be compared directly to the reported analysis. To refit ARIMA independently, run the commands below; they write to separate locations and do not replace the archived predictions. Use `--dry-run` to inspect the selected schedule without fitting.

```powershell
python -B Arima/arima_tvt_runner_v02.py --schedule results/splits/tvt_v02/h4/fold_schedule_evaluation.csv --fold-root results/splits/tvt_v02/h4 --base-config Arima/arima_baseline_config.json --out-dir local_check/arima_h4
python -B Arima/arima_tvt_runner_v02.py --out-dir local_check/arima_d1
```

## Reported results

The `paper_results/` directory contains aggregate tables for pooled and component-level MAE (`tabel_a_mae.csv`), paired FLF/MSE results (`tabel_c_ablasi.csv`), supporting metrics and coherence (`tabel_d_metrik_pendukung.csv`), and opening-price sensitivity (`tabel_e_skenario_open.csv`). Descriptive neural MAE values remain means and sample standard deviations across five separate runs, not ensemble MAE values.

| DM-HLN output | Role in the submitted manuscript | Aggregation order |
| --- | --- | --- |
| [Primary DM-HLN](paper_results/DM_Seed_Averaged_Forecasts_Revisi4.csv) | Table 4, the ensemble column of Table 5, and exploratory C2 | Average predicted OHLC values across the five seeds at each timestamp, then compute absolute errors. For C2, replace Open with the previous observed Close and repair High/Low within each seed before averaging. |
| [Mean-loss sensitivity](paper_results/tabel_b_dm_hln.csv) | Loss column of Table 5 | Compute absolute errors separately for each seed, then average the losses at each timestamp. |

Both analyses use paired targets, fold-aware HAC variance, the HLN adjustment, and Holm correction within each timeframe, target, and comparison family. Regenerate the ensemble table from the checksum-verified local archive; this step does not fit any model:

```powershell
python -B scripts/jurnal/dm_seed_averaged_forecasts.py --forecasts results_jurnal_revisi_v4/final/prediksi_skenario_open.csv --manifest results_jurnal_revisi_v4/final/manifest.json --output-dir local_check/seed_averaged_v10
```

The same command generates [seed-averaged MAE](paper_results/MAE_Seed_Averaged_Forecasts_Revisi4.csv) for the original and C2 forecasts, and [MSE-versus-benchmark tests](paper_results/DM_Seed_Averaged_MSE_vs_Benchmarks_Revisi4.csv). These supplementary tests use separate Holm families and do not change the main comparisons. Within each family, identical deterministic forecasts share one test. `mean_difference_pips` is the loss of `model_a` minus the loss of `model_b`, so a positive value favors `model_b`. Missing p-values indicate identical forecasts or losses, or a test that is not estimable. Rerunning the command requires the study's per-candle archive.
