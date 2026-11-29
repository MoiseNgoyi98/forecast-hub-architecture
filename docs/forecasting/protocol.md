# Evaluation protocol

This document fixes how the data is split in time, where forecasts start, what
a model may see, and how the final test is run. It applies to every model,
from the seasonal-naive baseline to the deep learning models. The code is in
`src/data/split.py` (periods and origins) and `src/data/windows.py` (inputs and
targets of one example); the checks are in `tests/test_leakage.py`.

## Periods

The split is chronological (principle P1 in `docs/forecasting/decisions.md`). Dates come
from `periods` in `configs/base.yaml`; both ends are inclusive.

| Period | Start | End | Use |
|--------|-------|-----|-----|
| Train | 2013-01-02 | 2016-03-31 | fitting models, scalers and encoders |
| Validation | 2016-04-01 | 2016-12-31 | model selection and tuning |
| Test | 2017-01-01 | 2017-08-15 | one final evaluation |

The panel starts on 2013-01-02 (decision D4), so the train period effectively
starts there although the config lists 2013-01-01. `get_periods` checks that
train ends before validation starts and validation ends before test starts.

The test period is locked: `slice_period(panel, "test", config)` raises a
`PermissionError` while `allow_test` is false (principle P4). It is unlocked
once, for the final evaluation.

## Forecast origins and horizons

A forecast origin `t` is the last day whose sales are known. From `t` the
model forecasts the 28 days `t+1 ... t+28` in one pass; the official scores
are read at horizons h = 7, 14 and 28, and all of h = 1 ... 28 are stored.

Evaluation origins are daily (`origin_step_days` = 1):

- the first origin is the day before the period starts, so the first target
  is the first day of the period;
- the last origin is the latest one with `t + 28 <=` end of the period.

The longest horizon fixes the origins, so the three horizons are scored on the
same origins and the same series. Daily origins mean that every horizon is
scored on every weekday, in equal shares up to one day, so the score at a
given h is not tied to one weekday and validation and test scores are
comparable. With a 7-day step, every validation origin would fall on a
Thursday and every test origin on a Saturday, and the error-by-horizon curve
would mix the effect of the horizon with the effect of the target weekday.

| Period | Origins | First origin | Last origin | First target | Last target |
|--------|--------:|--------------|-------------|--------------|-------------|
| Validation | 248 | 2016-03-31 | 2016-12-03 | 2016-04-01 | 2016-12-31 |
| Test | 200 | 2016-12-31 | 2017-07-18 | 2017-01-01 | 2017-08-15 |

With 50 series, this gives 12,400 validation and 10,000 test forecasts of 28
days each. Every day of each period is a target at some horizon; at a given
h, the targets are the days from period start + h - 1 to period end + h - 28.
Consecutive origins share 27 of their 28 target days, so the forecasts are
strongly overlapping: they give a finer average, not 248 independent samples.

The first validation origin lies in the train period and the first test origin
in the validation period. Only their input windows use those days; every
target lies inside the evaluated period.

Training origins are defined with the training pipeline. Whatever their
spacing, every target date must stay inside the train period;
`check_training_targets` enforces this.

## Inputs and targets

Each column of the panel has an availability in `src/data/schema.py`, and the
example builder selects columns only through it.

| Block | Dates | Columns |
|-------|-------|---------|
| past | `t-55 ... t` (lookback 56) | target (`sales`), past_only (oil, transactions), known_future |
| future | `t+1 ... t+28` | known_future only: calendar, holidays, events, `onpromotion`, `promo_recorded`, `is_closed_calendar` |
| static | — | store, family, city, state, store type, cluster |
| target | `t+1 ... t+28` | `sales` |

Sales, oil and transactions are therefore only seen up to the origin.
Promotions, holidays and calendar values are planned in advance and may be
used for the forecast days (principle P2).

Columns with availability `flag` never enter an input block:
`is_closed` is derived from the same day's sales, and `earthquake_period`
describes an event nobody could foresee.

Two perturbation tests check these rules, on synthetic data and on the real
panel at three seeded random validation origins:

- changing every sales, oil and transactions value dated after the origin
  leaves the past, future and static blocks exactly unchanged;
- changing every known-in-advance value dated after the origin changes only
  the future block.

## Evaluation harness

Every model is evaluated by the same function, `run_backtest` in
`src/eval/backtest.py`. A model implements `fit` and `predict`
(`src/models/base.py`) and never cuts its own inputs:

1. the model is fitted once on the rows dated up to the end of the train
   period (up to the end of validation for the final test run); the only flag
   it receives is `is_closed`, to mask closed days in the training loss;
2. at each origin the harness passes `past` (every non-flag column, dated at
   or before the origin) and `future_known` (known-in-advance and static
   columns of the 28 forecast days);
3. the model returns one forecast per series and horizon;
4. the harness joins the actual sales and the mask and scores the forecasts.

Scores per horizon are MAE, RMSE, WAPE (total absolute error / total sales),
MASE (mean over series of each series' MASE, each scaled by the in-sample
error of the lag-7 seasonal-naive forecast on the train period) and the gain
over the seasonal-naive lag-7 baseline, 1 - WAPE_model / WAPE_naive. A second
gain, against the better of the two seasonal-naive baselines (lag 7 and lag
364) at each horizon, shows whether a model beats the stronger naive forecast.

## Closed days

The target mask is `1 - is_closed`. Closed days (December 25, January 1, and
any whole-store closure) have a mask of 0: they count neither in the training
loss nor in the metrics. The sales of a closed day stay in the past block as
observed values, and the calendar closure `is_closed_calendar` is a
known-in-advance input, so a model can learn the drop around these days.

## Model selection (pre-registered)

These rules were fixed before any tuning run. They use the validation
origins only; the test period plays no part.

- **Selection score:** mean validation WAPE over the three official
  horizons, h = 7, 14 and 28 days.
- **Equal budget:** every model gets the same tuning budget: 6
  configurations, seed 42, lookback 56 days, feature group B. Settings not in
  the grid keep their current values.
  - GRU: hidden size {32, 64, 128} x learning rate {0.001, 0.003};
  - compact Transformer: d_model {32, 64, 128} x encoder layers {1, 2};
  - LightGBM: leaves per tree {31, 63, 127} x learning rate {0.03, 0.1}.
- **Ties:** two configurations whose scores differ by less than 0.001 are
  tied; the smaller model wins (fewer parameters; for LightGBM, fewer leaves
  in total).
- **Seeds:** the selected configuration of each model is trained with seeds
  42, 123 and 2026; its reported validation score is the mean over the three
  seeds, with the standard deviation.
- **Main deep learning model:** the one of GRU and Transformer with the lower
  mean-over-seeds selection score. If the difference is smaller than the
  larger of the two seed standard deviations, the GRU is the main model
  (simpler, fewer parameters).
- **Frozen settings:** the selected hyperparameters are written to
  `configs/final/`, with the number of epochs (boosting rounds for LightGBM)
  for the final refit set to the median best epoch over the three seeds.

## Ablation (pre-registered)

These rules were fixed before any ablation run. They use the validation
origins only; the test period plays no part. The plan is in
`configs/ablation.yaml`, the variants in `configs/features.yaml`.

- **Frozen settings:** every model keeps its frozen configuration
  (`configs/final/{model}.yaml`); nothing is re-tuned per variant, so a
  difference between variants comes from the inputs alone.
- **Variants:** groups A, B and C, plus one-variable variants:
  - `A_promo` = A + promotions (`onpromotion_scaled`, `promo_recorded`);
  - `A_hol` = A + holidays and events (national, local and any-scope
    day-off flags, `is_event`, `is_work_day`);
  - `B_oil` = B + oil price (past only);
  - `B_trans` = B + store transactions and their missing-value indicator
    (past only);
  - `B_no_promo_flag` = B without `promo_recorded` (effect of the
    promotion missingness before 2014-04-01);
  - `B_national_hol` = B with national day-off holidays only (effect of the
    holiday join scope; the any-scope flag is removed with the local one).
- **Runs:** GRU, all 9 variants; LightGBM, A, B and C; each with seeds 42, 123
  and 2026 (36 runs, one process per run).
- **Score:** mean validation WAPE over h = 7, 14 and 28 days, reported as the
  mean and standard deviation over the three seeds, with the difference
  from A and from B.
- **Decision rule:** group B stays the final feature set unless a variant's
  mean score is lower than B's by more than 2 x the larger of the two seed
  standard deviations. If several variants pass, the one with the lowest mean
  score is chosen. A chosen variant is then used for all three final models,
  and `configs/final/` is frozen again. The rule is applied to the GRU, the
  main model and the only model run on every variant. The LightGBM runs on
  A, B and C are reported as a check on whether the same pattern holds for a
  different model family.
- **Slices (descriptive only, no decision):** for the GRU on A, B and C,
  mean over seeds, at h = 7 and 28 days: WAPE on target days with and
  without a promotion, on holiday or event days and on other days, and by
  family.
- **Wording:** a variant with a lower score is "associated with lower
  error" on the validation origins. Predictive contribution is never read as
  a causal effect of promotions, holidays, oil or transactions on sales.

## Refit policy

- Model selection and tuning use the train period for fitting and the
  validation origins for scoring. A model is fitted once and kept fixed for
  all validation origins.
- After model selection, each final model is refitted once on train and
  validation together, with the frozen hyperparameters of `configs/final/` and
  a fixed number of epochs (boosting rounds for LightGBM): the median best epoch
  over the three validation seeds, since no data is left for early stopping.
  Scalers and encoders are refitted on the same dates.
- The refitted models are then frozen and forecast all 200 test origins without
  any further update, using only data dated at or before each origin as input.
- The test period is evaluated once. No choice is made on test results.

## Test evaluation (pre-registered)

These rules and the run list were fixed, and committed with the tag
`pre-test-freeze`, before the test period was opened. The plan is in
`configs/test.yaml`; the only code that reads the test period is
the `evaluate-test` command (see "Access to the test period" below).

- **Runs (15):**
  - baselines `naive_lag7`, `naive_lag364`, `naive_mean4w` (deterministic,
    one run each; `naive_lag7` first, as the reference of every gain);
  - `gru_B`, `transformer_B`, `lgbm_B`, each with seeds 42, 123 and 2026;
  - `gru_A` with the same seeds, as an out-of-sample check of the ablation
    (sales history and calendar only vs group B).
- **Refit:** each learned model is refitted **once per seed** on train and
  validation together (fit end 2016-12-31). Scalers and encoders are refitted
  on the same dates. Settings are the frozen ones of `configs/final/`; the
  training length is fixed: GRU 8 epochs, Transformer 10 epochs, LightGBM 798
  boosting rounds (`refit.epochs`), and `gru_A` 12 epochs, the same rule
  (median best epoch over the three seeds) applied to the `gru_A` ablation
  runs (best epochs 14, 7, 12). There is no early stopping and no validation
  data, so the learning-rate schedule driven by validation WAPE is not used:
  the learning rate stays at its initial value.
- **Frozen forecasts:** each refitted model forecasts all 200 test origins
  (2016-12-31 ... 2017-07-18, targets 2017-01-01 ... 2017-08-15) without any
  further update; at each origin it reads only data dated at or before the
  origin, plus the known-in-advance covariates of the forecast days.
- **Metrics:** MAE, RMSE, WAPE and MASE at h = 7, 14 and 28 days, computed on
  the open test days. The MASE scale stays the train-period in-sample MAE of
  the lag-7 seasonal-naive forecast. `gain_vs_naive` uses the test WAPE of
  `naive_lag7`; `gain_vs_best_naive` uses the lower test WAPE of `naive_lag7`
  and `naive_lag364` at each horizon (the same definition as on validation).
- **Reported score:** for each learned model and horizon, the mean and
  standard deviation over the three seeds of every metric and gain. A WAPE
  whose denominator is zero is reported as "undefined".
- **No change after opening:** no setting, run, metric or definition changes
  once the test period has been opened, and nothing is tuned on test scores.
  If a bug is found afterwards, it is fixed, recorded in `docs/forecasting/decisions.md`,
  and **every** test run is redone with the fix.

### Access to the test period

`configs/base.yaml` keeps `allow_test: false`. The `evaluate-test` command
opens the lock in memory only, and refuses to run unless all three hold:
`--unlock-test` is given, the source paths have no uncommitted change, and
the tag `pre-test-freeze` points at the current commit. It refuses a second
evaluation when test results already exist (`--resume` only completes an
interrupted one). Each run is a separate process. Outputs: `results/test/`
(predictions, metrics per horizon, family and store); every run is registered
in `results/runs/runs.csv` with `period = test`.
