# ADR 0001: Golden master before any refactoring

- Status: accepted
- Date: 2026-11-27

## Context

The redesign must keep the forecasts and scores of the original code
unchanged (behaviour preservation). The existing suite (293 tests) checks
components on synthetic data; none compares the real models on the real panel
with the stored results. The baseline (`00_baseline.md`) also showed:

- `models/` holds the trained networks (`best.pt`, `config.yaml`, scalers),
  but the code has no loading path: `NeuralForecaster.fit` always trains.
- `results/` keeps the score tables (`results/metrics/`) but no prediction
  files (they are not under version control and were not kept).
- No LightGBM model is saved.
- The test period may not be evaluated again; validation is the only period
  available for checks.
- The networks were trained and scored on the MPS GPU; PyTorch and LightGBM
  cannot run in one process (two OpenMP runtimes).

## Decision

Record a golden master of the current code and test it before any structural
change.

1. **Forecast fixtures.** For 7 models (3 seasonal baselines; GRU and
   Transformer selection runs, seed 42; the GRU final refit, seed 42;
   LightGBM with the frozen settings, seed 42), the forecasts at 10 validation
   origins evenly spread over the period, all 50 series, h = 1 ... 28, are
   stored as Parquet in `tests/golden/` (14,000 rows per model, 1.3 MB).
   They are produced by the harness functions themselves (`cut_inputs`,
   `predict`, `check_forecast`, `attach_actuals`, `validate_predictions`).
2. **Score check against the stored results.** The full validation backtest
   (248 origins) is recomputed through `run_backtest`, with its output in a
   temporary directory, and MAE, RMSE, WAPE, MASE and the number of scored
   rows are compared with `results/metrics/{run}_val.csv` and `_by_h.csv`.
   This replaces a check on stored predictions, which do not exist.
3. **Saved networks restored, not retrained.** A test helper rebuilds a
   `NeuralForecaster` from `config.yaml`, the scalers and `best.pt`; its
   configuration hash must equal the one in the run registry. (Since the
   model store, ADR 0005, the networks are restored through
   `TorchModelStore` and wrapped in `PretrainedForecaster`.)
4. **CPU only, exact comparison.** Networks run on the CPU, where repeated
   runs are bit-identical; forecasts are compared exactly. The stored neural
   scores come from MPS: float32 kernels differ by up to 1.8e-7 relative per
   forecast, which moved the scores by at most 4.9e-8 relative, so those
   comparisons use a relative tolerance of 1e-6. Baseline scores are exact.
5. **LightGBM refitted, in its own process.** It is fitted on the train
   period with the frozen settings, the validation origins choosing the
   early-stopping round as in the stored run `lgbm_B_seed42`. Two fits with
   seed 42 were bit-identical and reproduced the stored validation scores
   exactly, so its fixture is compared exactly. The test takes about 90 s
   and is marked `slow`.

## Alternatives considered

- **Compare only the stored score tables.** Aggregated scores can hide
  offsetting changes in single forecasts, and a failing score says nothing
  about where the change is.
- **Store all validation predictions** (347,200 rows per model). Too large to
  keep in the test fixtures for seven models; the score check covers the
  full period without storing it.
- **Record the golden master on MPS.** MPS kernels are not guaranteed to be
  deterministic between runs, so the reference would be noisy.
- **Use a tolerance for the forecasts as well.** Not needed on the CPU, and an
  exact comparison catches the smallest unintended change.
- **Add a loading path to `src/` now.** That would be a change of the code
  before its safety net exists; the restore helper lives in `tests/` and can
  be replaced by the model store of the target architecture later.
- **Save the LightGBM booster.** The refit is deterministic and reproduces the
  stored run, so a second artifact to manage is not needed.

## Consequences

- Every later step must keep `tests/test_golden_master.py` green; the
  fixtures change only when a change of forecasts is intended and recorded
  in an ADR (`python -m tests.golden_master write --overwrite`).
- The test relies on `data/processed/` and `models/`, which are not under
  version control; on a checkout without them it is skipped.
- The full suite takes about 145 s instead of 25 s (about 35 s for the fast
  golden tests, 90 s for the LightGBM refit). `pytest.ini` leaves out the
  `slow` tests by default (306 tests, about 40 s); `pytest -m ""` runs the full
  suite, which is required before every commit.
- The fixtures depend on library versions (`requirements.txt`); a version
  upgrade that changes the floats is a deliberate rebuild, not a silent one.
- The refit `gru_B_refit_seed42` forecasts validation days it was trained on;
  its fixture is a reference for the restore-and-predict path only.
- The test-period lock stays closed: the panel is loaded without test rows
  and no test score is recomputed.
