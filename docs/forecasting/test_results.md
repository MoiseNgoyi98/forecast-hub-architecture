# Test results

Single evaluation on the held-out test period, run as fixed in `docs/forecasting/protocol.md`
("Test evaluation (pre-registered)") and `configs/test.yaml`.

- **Origins:** 200 daily origins, 2016-12-31 ... 2017-07-18; targets
  2017-01-01 ... 2017-08-15. Scores at h = 7, 14 and 28 days, on open days.
- **Refit:** each learned model was refitted once per seed (42, 123, 2026) on
  train + validation (fit end 2016-12-31) with its frozen settings and a fixed
  length (GRU group B 8 epochs, Transformer 10 epochs, LightGBM 798 boosting
  rounds, GRU group A 12 epochs), then frozen for all 200 origins.
- **Reported score:** mean (standard deviation) over the three seeds; the
  baselines are deterministic single runs. MASE is scaled by the train-period
  in-sample MAE of the lag-7 seasonal-naive forecast (per series, then
  averaged over series).
- **Gains:** `gain_vs_naive` = 1 - WAPE / WAPE(`naive_lag7`), both on the test
  origins. On test, `naive_lag7` has a lower WAPE than `naive_lag364` at every
  official horizon, so `gain_vs_best_naive` equals `gain_vs_naive` for every
  model.
- **Undefined values:** no WAPE in these tables has a zero denominator (no
  "undefined" entry at model, family or store level).
- **Sources:** `results/test/test_summary.csv`, `results/test/val_vs_test.csv`,
  `results/test/test_wape_by_family.csv`, `results/test/test_wape_by_store.csv`,
  `results/test/test_runtime.csv`; per-run files in `results/test/metrics/`.

One code fix was needed while running the evaluation (a process crash, not a
change of any setting); all runs were then repeated on the fixed code, as the
protocol requires. Details: `docs/forecasting/decisions.md`, 2026-11-16.

## Scores at h = 7, 14 and 28 days

| Model | h | MAE | RMSE | WAPE | MASE | Gain vs naive_lag7 |
|---|---|---|---|---|---|---|
| naive_lag7 | 7 | 445.59 | 1039.70 | 0.1790 | 1.1552 | 0.0000 |
| naive_lag7 | 14 | 440.29 | 1063.59 | 0.1769 | 1.1419 | 0.0000 |
| naive_lag7 | 28 | 384.65 | 953.74 | 0.1551 | 1.0813 | 0.0000 |
| naive_lag364 | 7 | 447.89 | 1281.84 | 0.1799 | 1.1368 | -0.0052 |
| naive_lag364 | 14 | 444.86 | 1277.39 | 0.1788 | 1.1321 | -0.0104 |
| naive_lag364 | 28 | 434.08 | 1266.28 | 0.1751 | 1.1144 | -0.1285 |
| naive_mean4w | 7 | 373.65 | 870.69 | 0.1501 | 0.9595 | 0.1615 |
| naive_mean4w | 14 | 367.30 | 877.11 | 0.1476 | 0.9543 | 0.1658 |
| naive_mean4w | 28 | 377.19 | 872.59 | 0.1521 | 0.9891 | 0.0194 |
| gru_B | 7 | 286.66 (12.70) | 651.97 (27.06) | 0.1151 (0.0051) | 0.7845 (0.0159) | 0.3567 (0.0285) |
| gru_B | 14 | 290.93 (13.46) | 660.29 (28.00) | 0.1169 (0.0054) | 0.7926 (0.0177) | 0.3392 (0.0306) |
| gru_B | 28 | 289.60 (11.12) | 656.42 (24.75) | 0.1168 (0.0045) | 0.7965 (0.0117) | 0.2471 (0.0289) |
| transformer_B | 7 | 291.81 (5.81) | 665.40 (18.26) | 0.1172 (0.0023) | 0.8018 (0.0054) | 0.3451 (0.0130) |
| transformer_B | 14 | 293.87 (5.50) | 668.96 (17.51) | 0.1181 (0.0022) | 0.8058 (0.0079) | 0.3325 (0.0125) |
| transformer_B | 28 | 290.42 (5.73) | 655.65 (17.73) | 0.1171 (0.0023) | 0.8073 (0.0021) | 0.2450 (0.0149) |
| lgbm_B | 7 | 297.95 (0.98) | 690.61 (4.50) | 0.1197 (0.0004) | 0.7777 (0.0039) | 0.3313 (0.0022) |
| lgbm_B | 14 | 298.50 (1.20) | 689.87 (5.50) | 0.1199 (0.0005) | 0.7859 (0.0041) | 0.3220 (0.0027) |
| lgbm_B | 28 | 295.35 (2.10) | 679.17 (7.21) | 0.1191 (0.0008) | 0.7952 (0.0050) | 0.2322 (0.0055) |
| gru_A | 7 | 289.08 (4.68) | 678.70 (11.79) | 0.1161 (0.0019) | 0.7917 (0.0043) | 0.3513 (0.0105) |
| gru_A | 14 | 290.44 (4.12) | 678.17 (11.41) | 0.1167 (0.0017) | 0.7979 (0.0028) | 0.3403 (0.0094) |
| gru_A | 28 | 286.41 (2.78) | 663.60 (7.20) | 0.1155 (0.0011) | 0.7957 (0.0018) | 0.2554 (0.0072) |

MAE and RMSE are in units of sales per series and day.

![Test WAPE by horizon](../../results/figures/test_wape_by_horizon.png)

`results/figures/test_wape_by_horizon.png`: WAPE for h = 1 ... 28 days (mean
over seeds, band = min-max over seeds). The four learned models stay between
WAPE 0.115 and 0.122 at every horizon, below the three baselines; the
`naive_lag7` curve moves in 7-day blocks (its source day is one to four weeks
old), with the highest block at h = 15-21 days, as on validation.

## Comparison with the baselines

- Every learned model has a lower WAPE and MASE than `naive_lag7` (the
  official reference) at all three horizons: gains of 0.33-0.36 at h = 7 days,
  0.32-0.34 at h = 14 days and 0.23-0.26 at h = 28 days.
- `naive_lag7` is the best seasonal-naive baseline on test at h = 7, 14 and 28
  days (on validation it was `naive_lag364`), so the gains against the best
  naive baseline are the same numbers.
- `naive_mean4w` (mean of the same weekday over four weeks) is the strongest
  simple comparison: WAPE 0.1501 / 0.1476 / 0.1521. The learned models are
  0.028-0.037 WAPE lower at every official horizon.

## Learned models among themselves

Mean test WAPE over h = 7, 14 and 28 days, per seed (42, 123, 2026), with the
mean and standard deviation over seeds:

| Model | Seed 42 | Seed 123 | Seed 2026 | Mean (std) |
|---|---|---|---|---|
| gru_B | 0.1211 | 0.1112 | 0.1166 | 0.1163 (0.0050) |
| transformer_B | 0.1152 | 0.1198 | 0.1174 | 0.1175 (0.0023) |
| lgbm_B | 0.1196 | 0.1201 | 0.1190 | 0.1196 (0.0006) |
| gru_A | 0.1155 | 0.1178 | 0.1151 | 0.1161 (0.0015) |

- The GRU (group B), the Transformer and the GRU on group A differ by at most
  0.0014 in mean score, less than the seed standard deviation of the GRU
  (0.0050); the order of their means differs between horizons (h = 7 days:
  GRU B, GRU A, Transformer; h = 14 and 28 days: GRU A, GRU B, Transformer).
- LightGBM has the highest mean WAPE of the four (0.0021-0.0035 above the
  others) and the smallest seed spread, but the lowest MASE at h = 7 and 14
  days. WAPE weights series by volume while MASE weights every series equally;
  the two rankings are consistent with LightGBM having relatively smaller
  errors on lower-volume series (not checked per series here).
- The GRU's seed spread is larger on test (std 0.0045-0.0054 WAPE) than on
  validation (0.0011-0.0023); the single-seed score of the main model would
  range from 0.1112 to 0.1211 depending on the seed alone.

## Feature ablation out of sample: gru_A vs gru_B

| h | gru_A | gru_B | A - B |
|---|---|---|---|
| 7 | 0.1161 (0.0019) | 0.1151 (0.0051) | +0.0010 |
| 14 | 0.1167 (0.0017) | 0.1169 (0.0054) | -0.0002 |
| 28 | 0.1155 (0.0011) | 0.1168 (0.0045) | -0.0013 |

On validation, group A (sales history and calendar only) had a higher WAPE
than group B at every horizon. On the test origins the two groups are within
0.0013 of each other, inside the seed spread of either model, and their order
changes with the horizon. On these test origins, the promotion and holiday
covariates of group B are not associated with a lower error of the GRU than
sales history and calendar alone. This is a statement about forecast accuracy
on this period, not about any effect of promotions or holidays on sales.

## Validation to test

WAPE, mean over seeds (validation: stability runs for group B, ablation runs
for `gru_A`; test: refitted runs):

| Model | h = 7 val -> test | h = 14 val -> test | h = 28 val -> test |
|---|---|---|---|
| naive_lag7 | 0.1946 -> 0.1790 | 0.1897 -> 0.1769 | 0.1751 -> 0.1551 |
| naive_lag364 | 0.1638 -> 0.1799 | 0.1642 -> 0.1788 | 0.1589 -> 0.1751 |
| naive_mean4w | 0.1493 -> 0.1501 | 0.1493 -> 0.1476 | 0.1584 -> 0.1521 |
| gru_B | 0.1138 -> 0.1151 | 0.1158 -> 0.1169 | 0.1119 -> 0.1168 |
| transformer_B | 0.1124 -> 0.1172 | 0.1144 -> 0.1181 | 0.1114 -> 0.1171 |
| lgbm_B | 0.1170 -> 0.1197 | 0.1177 -> 0.1199 | 0.1116 -> 0.1191 |
| gru_A | 0.1144 -> 0.1161 | 0.1169 -> 0.1167 | 0.1172 -> 0.1155 |

- The group B models have a higher WAPE on test than on validation at every
  horizon: +0.0011 to +0.0049 (GRU), +0.0036 to +0.0057 (Transformer) and
  +0.0022 to +0.0076 (LightGBM), i.e. 1.0% to 6.8% of the validation WAPE. The
  validation scores were also used for early stopping and model selection, so
  some optimism in them is expected.
- `gru_A` changes by -0.0017 to +0.0017.
- The baselines move in opposite directions: `naive_lag7` improves by 0.013-0.020
  and `naive_lag364` worsens by 0.014-0.016; the reasons are not analysed here.
- On validation the Transformer had the lowest mean score of the three group B
  models; on test it is between the GRU and LightGBM. The pre-registered rule
  that kept the GRU as the main model is unchanged by this result.

## Slices (h = 7 and 28 days)

WAPE by family and by store, mean over seeds: `results/test/test_wape_by_family.csv`
and `results/test/test_wape_by_store.csv`. A first reading, without
interpretation beyond the numbers:

- Families: BREAD/BAKERY has the lowest learned-model WAPE (0.104-0.113);
  CLEANING (0.116-0.128) and MEATS (0.116-0.133) the highest. LightGBM has the lowest WAPE on MEATS (0.1164
  at h = 7 vs 0.1208-0.1318 for the networks); the GRU on group B the lowest
  on CLEANING and DELI.
- Stores: store 46 has the highest learned-model WAPE (0.139-0.164); store 3,
  11, 37 and 51 the lowest (0.092-0.110). LightGBM is lowest on stores 3, 11,
  37 and 51, and highest of the four on stores 45, 46, 47 (h = 7 days) and 50.

The slice analysis (promotion and holiday days, representative series,
residuals) belongs to the model analysis.

## Compute

15 runs, 614.1 s (10.2 minutes) in total (`results/test/test_runtime.csv`):
GRU group B 52.5-52.9 s per run, Transformer 46.7-49.3 s, LightGBM 27.5-27.9 s,
GRU group A 72.7-75.2 s (12 epochs), baselines 1.9-2.7 s. The networks ran on
the Apple M5 GPU (MPS), LightGBM and the baselines on the CPU. Totals by model,
including the runs repeated after the code fix: `docs/forecasting/compute_budget.md`.
