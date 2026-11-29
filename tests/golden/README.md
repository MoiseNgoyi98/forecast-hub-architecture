# Golden master fixtures

Forecasts of the current code, recorded once, at ten fixed validation origins.
`tests/test_golden_master.py` recomputes them and requires identical values,
so any change of features, scaling, model code or harness that moves a
forecast is caught. Design and rationale: `docs/architecture/adr/0001-golden-master.md`.

## Content

One Parquet file per model, `forecasts_{run}.parquet`, 14,000 rows each
(10 origins x 50 series x h = 1 ... 28), 1.3 MB in total.

| File | Model | Source of the model |
|------|-------|---------------------|
| `forecasts_naive_lag7.parquet` | seasonal naive, 7 days | no fitting |
| `forecasts_naive_lag364.parquet` | seasonal naive, 364 days | no fitting |
| `forecasts_naive_mean4w.parquet` | mean of the last 4 same weekdays | no fitting |
| `forecasts_gru_B.parquet` | GRU, feature group B, seed 42 | `models/gru_B/` (fitted on train) |
| `forecasts_transformer_B.parquet` | Transformer, group B, seed 42 | `models/transformer_B/` (fitted on train) |
| `forecasts_gru_B_refit_seed42.parquet` | GRU, group B, final refit, seed 42 | `models/gru_B_refit_seed42/` (fitted on train + val) |
| `forecasts_lgbm_B_seed42.parquet` | LightGBM, group B, seed 42, frozen settings of `configs/final/lgbm.yaml` | refitted on train (see below) |

Columns are those of the harness predictions (`attach_actuals` in
`src/domain/evaluation.py`): `origin_date, store_nbr, family, h, target_date,
y_true, y_pred, model, mask`; `mask` = 0 on closed days (13,950 scored rows of
14,000 per file).

## Origins

The ten origins are evenly spread over the 248 daily validation origins
(`np.linspace(0, 247, 10)` rounded, `golden_origins` in `tests/golden_master.py`):

2016-03-31, 2016-04-27, 2016-05-25, 2016-06-21, 2016-07-19, 2016-08-15,
2016-09-12, 2016-10-09, 2016-11-06, 2016-12-03.

The first one forecasts the first validation day, the last one ends on the
last validation day (2016-12-31). The panel is read through `load_panel` with
`allow_test: false`, so no test-period row is loaded.

## How they were produced

```bash
python -m tests.golden_master write
```

on 2026-11-27, from commit `c0506b6` plus the golden-master test code, with
Python 3.11.17, torch 2.15.0, lightgbm 4.7.0, numpy 2.4.6, pandas 3.1.1
(Apple M5, macOS 26.5.1).

- Every forecast goes through the harness functions `cut_inputs`, `predict`,
  `check_forecast`, `attach_actuals` and `validate_predictions`, exactly as
  in `run_backtest`, without writing result files.
- Saved networks are restored from `config.yaml`, the fitted scalers and
  `best.pt` through the model store (`src/infrastructure/torch/model_store.py`)
  and run on the CPU. They were trained
  on the MPS GPU; on the CPU, repeated runs are bit-identical.
- The final refit `gru_B_refit_seed42` was fitted on train + val, so its
  forecasts at validation origins are in-sample. They are a regression
  reference for the restore-and-predict path, not a score.
- No LightGBM model is saved. LightGBM is fitted again in a separate process
  (no PyTorch): frozen settings, seed 42, trained on the train period, with
  the validation origins choosing the early-stopping round as in the stored
  validation run `lgbm_B_seed42`. Two fits gave bit-identical forecasts
  (1,526 rounds, best round 1,426, 89,838 leaves, 1,008,000 training rows);
  the fixture is the first fit.

## Checks in `tests/test_golden_master.py`

| Check | Comparison |
|-------|------------|
| Golden forecasts of the baselines and the saved networks | exact |
| Configuration hash of each saved network = the hash in `results/runs/runs.csv` | exact |
| Validation MAE, RMSE, WAPE, MASE, scored rows (h = 7, 14, 28 and h = 1 ... 28) of the baselines vs `results/metrics/` | exact |
| Same scores of `gru_B` and `transformer_B` vs `results/metrics/` | relative 1e-6 (stored scores come from MPS; observed gap 4.9e-8) |
| LightGBM refit: golden forecasts and validation scores vs `results/metrics/` (marked `slow`, about 90 s; run with `pytest -m ""`) | exact |

The tests need `data/processed/panel.parquet` and `models/`, which are not
under version control; without them they are skipped.

## Rebuilding

Rebuild only when a change of forecasts is intended and recorded in an ADR:

```bash
python -m tests.golden_master write --overwrite
```

Without `--overwrite` existing fixtures are never replaced.

## Training and panel-build fixtures

The forecast fixtures above restore trained networks; they never train one.
`tests/golden_training.py` records what training produces, so that changes to
the training path (loop, early stopping, scheduler, checkpoint and log files,
fit skeleton) are checked as well. Built with

```bash
python -m tests.golden_training write
```

on 2026-11-27, same environment as above, on the CPU.

| File | Content |
|------|---------|
| `training_history.parquet` | epoch, training loss, validation WAPE and learning rate of each epoch (wall-clock seconds left out) |
| `training_forecasts.parquet` | forecasts of each trained network at the 7 validation origins of the synthetic configuration (784 rows) |
| `training_summary.json` | best epoch, epochs run, parameter count, SHA-256 of the final weights and of the saved checkpoint, files written |
| `panel_build.parquet` | `build_panel` applied to the synthetic raw frames of `tests/test_clean.py` (448 rows) |

Four training scenarios on the synthetic panel of `tests/feature_fixtures.py`
(2 series), feature group B, seed of `tests/synthetic.py`:

| Scenario | Network | Training | Epochs run / best |
|----------|---------|----------|-------------------|
| `gru_early_stopping` | GRU, hidden 16 | train period, early stopping and plateau scheduler on the validation origins, up to 12 epochs | 6 / 3 |
| `transformer_early_stopping` | Transformer, d_model 16 | same | 5 / 2 |
| `gru_refit` | GRU | train + validation, 3 epochs, no validation | 3 / 3 |
| `transformer_refit` | Transformer | same | 3 / 3 |

The early-stopping runs stop before the epoch limit and halve the learning
rate, so both branches of the loop are covered. Two runs in separate
processes gave identical weights, histories and forecasts; the tests in
`tests/test_golden_training.py` compare everything exactly and take about
3 seconds, without `data/` or `models/`.

### Panel rebuilt from the real raw files

`tests/test_golden_training.py::test_real_panel_rebuilds_the_stored_panel`
rebuilds the panel from `data/raw/` (train, stores, oil, holidays_events and
transactions; never `test.csv` or `sample_submission.csv`) with the stores and
families of `configs/subset.yaml` and the panel settings of
`configs/base.yaml`, exactly as the `build-panel` command does, and compares it
with `data/processed/panel.parquet` (84,350 rows) exactly. Building the panel
reads every date by design; the stored panel is read through `load_panel`
with the test lock opened in memory only, and nothing is scored. The test
takes about half a second and is skipped when `data/raw/` or the stored panel
is missing (`data/` is not under version control).

## Golden outputs of the commands

`tests/test_golden_outputs.py` (marked `slow`, about 25 s, needs `data/`) runs
every command of the pipeline in the order of `scripts/reproduce.sh` inside a
sandbox copy of the project (`tests/golden_outputs.py`): `src/`, `scripts/`,
`configs/`, `docs/` and `results/` copied into a temporary directory,
`data/raw/` linked read-only, the stored panel copied. Two changes are made to
every command run: the git check of an official run is skipped (the sandbox is
no checkout) and launching a training run fails, so the grid, seed and
ablation commands only rebuild their summaries from the stored runs. Nothing
is written to the repository. The outputs were recorded with one script per
command, before the logic moved into the commands; the commands write the same
files.

The 56 files the commands write are compared with the files of the repository;
the test also requires that the commands write exactly these files (plus the
three baseline prediction files, which are not under version control). The
ablation summary and the test summary stop at prediction files that are not
part of the project, after writing their tables. The audit, the subset
selection and the panel build read every date of the raw files, as the
original runs did; nothing is fitted or scored on the test period.

Every field is compared exactly, except four that record when or where a run
happened, never what it computed:

| File | Field not compared | Why |
|------|--------------------|-----|
| `results/metrics/naive_*_val.csv`, `naive_*_val_by_h.csv` | `runtime_s` | wall-clock seconds of the run |
| `configs/subset.yaml` | the `generated:` line and the header comment | the date the file is written; the header names the program that wrote the file. The stored file is frozen byte for byte (its fingerprint is in every registry row), so its header still names the script of its date |
| `results/runs/runs.csv` | everything but the identity columns `run_name`, `model`, `group`, `seed`, `config_hash`, `subset_hash` | the registry appends a row per run (status, times, timestamp, git state and machine change); the stored rows must be unchanged and each appended row must repeat the identity of its stored run. Its `subset_hash` is the fingerprint of the subset file the run used, so it is compared with the fingerprint of that file (equal to the stored file apart from its `generated:` date) |
| `docs/forecasting/environment.md` | the commit line and the bullets of the "Hardware" and "Software" sections | the commit and the machine the document was written on |

Figures are compared by their decoded pixels (the stored PNG files carry no
text chunks).

### Model analysis on validation data only

The analysis reads stored forecasts that are not part of the project, so it
runs in a second sandbox on substitute inputs (`run_analysis_sandbox`):

- the panel file holds no row after 2016-12-31 (the real validation end), so
  the analysis cannot read the test period even when it opens the lock;
- `configs/base.yaml` of the sandbox places the analysis "test" window on the
  real validation period (2016-04-01 to 2016-12-31) and its "val" window on
  2015-07-01 to 2016-03-31 (train period), with one origin a week;
- forecast files for every label and seed the analysis reads (33 files), plus
  the GRU ablation variant C of the ablation slices (3 files, added last so
  that the factors of the others are unchanged): the
  baselines keep their own forecasts; each learned label and seed gets the
  weekly naive forecast scaled by its own fixed factor. Nothing is trained or
  restored.

The 19 tables are stored in `analysis/` and the pixel fingerprints of the 16
figures in `analysis_figures.json`; two runs gave identical outputs. Rebuild
only when a change of the analysis is intended:

```bash
python -m tests.golden_outputs write-analysis --overwrite
```

### Ablation slices and figures, test-summary figure

In the commands sandbox, the ablation summary and the test summary stop at
prediction files that are not in the project, after writing their tables. On
the substitute inputs above they run to the end, after the analysis
(`FOLLOWUP_RUNS`); recorded with the scripts as they were before their
logic moved:

- `followup/ablation_slices_val.csv`: GRU A, B, C, WAPE by promotion day, day
  type and family, from the substitute ablation forecasts (train-period dates);
- `followup/figures.json`: pixel fingerprints of `ablation_val.png` and
  `ablation_by_horizon_val.png` (drawn from the stored ablation scores; both
  equal the figures in `results/figures/`) and of `test_wape_by_horizon.png`
  (stored test scores; its title counts the origins of a substitute file, so
  it differs from the stored figure in that number only).

```bash
python -m tests.golden_outputs write-followup --overwrite
```
