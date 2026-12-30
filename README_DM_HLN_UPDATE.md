# DM-HLN supplement for manuscript v10

This supplement uses the existing Revisi 4 forecasts from the five fixed-configuration seeds (42, 123, 2024, 177850, and 692169). There is no retraining or equal-budget retuning. Arithmetic seed averaging evaluates a combined forecast; it is not a new forecasting architecture.

| Aggregate file | Contents |
| --- | --- |
| [Primary DM-HLN](paper_results/DM_Seed_Averaged_Forecasts_Revisi4.csv) | OHLC, HLC and individual components; the primary, FLF/MSE ablation and exploratory C2 comparisons. |
| [Mean-loss sensitivity](paper_results/tabel_b_dm_hln.csv) | Existing DM-HLN tests on the mean of seed-specific absolute losses, with their original comparison families. |
| [Seed-averaged MAE](paper_results/MAE_Seed_Averaged_Forecasts_Revisi4.csv) | MAE in pips of the combined forecast for the original predictions (A) and Open anchoring plus coherence repair (C2). A single deterministic forecast is used for each benchmark. These are not the individual-run mean and SD in manuscript Table 3. |
| [MSE versus benchmarks](paper_results/DM_Seed_Averaged_MSE_vs_Benchmarks_Revisi4.csv) | Supplementary tests of seed-averaged MSE-LSTM and MSE-BiLSTM against deterministic benchmarks, with separate Holm correction by timeframe and target. One representative is retained when deterministic component forecasts are identical. |

For C2, replace Open with the previous observed Close and repair High/Low within each seed's forecast before averaging the four components across seeds. Averaging before taking the High/Low extrema is a different procedure and is not used for the Revisi 4 C2 comparisons.

`mean_difference_pips` is loss of `model_a` minus loss of `model_b`; a positive difference favors `model_b`. Deterministic duplicate forecasts are represented by a single test. All adjusted p-values in the published CSVs are Holm-adjusted within each timeframe, target, and comparison family. Missing p-values indicate a test was not estimable or that forecasts or loss series were identical. The script and aggregate outputs are public, but exact recomputation requires authorized access to the price-bearing Revisi 4 archive. See the [reproduction instructions](README.md#reported-results).
