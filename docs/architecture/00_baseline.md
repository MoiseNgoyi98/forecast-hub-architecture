# Baseline: the starting architecture, measured

Measured on 2026-11-27, before any structural change to `src/`, `scripts/` or
`tests/`. Every later step is compared with these numbers
(`before_after.md`).

Environment: Python 3.11.17 (`.venv`, uv), packages of `requirements.txt`;
measurement tools pinned in `requirements-dev.txt` (radon 6.0.1,
pytest-cov 7.1.0, import-linter 2.17). pydeps was not installed because
Graphviz is not available on this machine; the import graph below is built
from the AST of every module instead.

## 1. Size

Lines = physical lines; SLOC = source lines without comments and blank lines
(`radon raw`). `__init__.py` files are empty and counted in the file total.

| Package (`src/`) | Files | Lines | SLOC |
|------------------|------:|------:|-----:|
| analysis | 7 | 1,262 | 921 |
| data | 10 | 1,565 | 1,037 |
| eval | 3 | 682 | 489 |
| features | 2 | 508 | 360 |
| models | 8 | 1,034 | 771 |
| train | 5 | 731 | 510 |
| utils | 5 | 351 | 194 |
| **total** | **40** | **6,133** | **4,282** |

| Script (`scripts/`) | Lines | SLOC |
|---------------------|------:|-----:|
| analyze_ablation.py | 301 | 253 |
| build_features.py | 86 | 65 |
| build_panel.py | 315 | 276 |
| compare_models.py | 178 | 130 |
| evaluate_test.py | 161 | 115 |
| report_env.py | 198 | 163 |
| run_ablation.py | 67 | 43 |
| run_analysis.py | 718 | 612 |
| run_audit.py | 709 | 643 |
| run_baseline.py | 136 | 103 |
| run_grid.py | 139 | 107 |
| run_seeds.py | 162 | 127 |
| select_subset.py | 157 | 126 |
| summarize_test.py | 229 | 177 |
| train.py | 128 | 102 |
| **total (15 Python scripts)** | **3,684** | **3,042** |
| reproduce.sh (shell) | 129 | - |

Tests: 25 Python files, 4,441 lines.

## 2. Import graph between `src` packages

Each edge counts the import statements from one package to another (imports
inside the same package are not shown). Two of them are imported lazily,
inside a function (`src/train/run.py:58` and `:68`); all others are imported
at module level.

| From \ To | analysis | data | eval | features | models | train | utils | fan-out |
|-----------|:--------:|:----:|:----:|:--------:|:------:|:-----:|:-----:|:-------:|
| analysis | | 2 | **1** | 2 | | | | 3 |
| data | | | | | | | **1** | 1 |
| eval | | 4 | | | **1** | | 3 | 3 |
| features | | 4 | | | | | 1 | 2 |
| models | | 7 | **1** | 2 | | **1** | 3 | 5 |
| train | **1** | 4 | **3** | 1 | **5** | | 6 | 6 |
| utils | | **1** | | | | | | 1 |
| **fan-in** | 1 | 6 | 3 | 3 | 2 | 1 | 5 | |

21 package edges, 54 import statements. Bold edges lie on a dependency cycle.

```mermaid
flowchart LR
    classDef cyc1 fill:#fde2e2,stroke:#c0392b
    classDef cyc2 fill:#fdebd0,stroke:#d35400
    analysis:::cyc1
    eval:::cyc1
    models:::cyc1
    train:::cyc1
    data:::cyc2
    utils:::cyc2
    features

    train ==>|5| models
    models ==>|1| train
    models ==>|1| eval
    eval ==>|1| models
    train ==>|3| eval
    train ==>|1| analysis
    analysis ==>|1| eval
    data ==>|1| utils
    utils ==>|1| data

    analysis -->|2| data
    analysis -->|2| features
    eval -->|4| data
    eval -->|3| utils
    features -->|4| data
    features -->|1| utils
    models -->|7| data
    models -->|2| features
    models -->|3| utils
    train -->|4| data
    train -->|1| features
    train -->|6| utils
```

Thick arrows: edges inside a strongly connected component (each one lies on a
cycle). Red: component {analysis, eval, models, train}; orange: component
{data, utils}. `features` is the only package outside any cycle.

### Dependency cycles

Two strongly connected components, five elementary cycles.

**C1 eval <-> models**

- `src/eval/backtest.py:28`: `from src.models.base import FORECAST_COLUMNS, Forecaster`
- `src/models/lgbm.py:23`: `from src.eval.metrics import wape`

**C2 models <-> train**

- `src/models/neural.py:35`: `from src.train.trainer import (TrainingResult, TrainingSettings, make_wape_evaluator, train_model)`
- `src/train/refit.py:22`: `from src.models.base import Forecaster`
- `src/train/refit.py:23`: `from src.models.naive import SeasonalMean, SeasonalNaive`
- `src/train/run.py:19`: `from src.models.base import Forecaster`
- `src/train/run.py:58`: `from src.models.lgbm import LightGBMForecaster` (lazy)
- `src/train/run.py:68`: `from src.models.neural import NeuralForecaster` (lazy)

**C3 models -> train -> eval -> models**

- `src/models/neural.py:35` (above)
- `src/train/refit.py:21`: `from src.eval.backtest import BacktestResult, run_backtest`
- `src/train/run.py:18`: `from src.eval.backtest import BacktestResult, run_backtest`
- `src/train/trainer.py:30`: `from src.eval.metrics import wape`
- `src/eval/backtest.py:28` (above)

**C4 train -> analysis -> eval -> models -> train**

- `src/train/trainer.py:28`: `from src.analysis.style import model_color, style_axes`
- `src/analysis/ablation.py:13`: `from src.eval.metrics import wape`
- `src/eval/backtest.py:28` and `src/models/neural.py:35` (above)

**C5 data <-> utils**

- `src/data/load.py:10`: `from src.utils.config import load_config`
- `src/utils/runinfo.py:19`: `from src.data.load import PROJECT_ROOT`

### Imports from scripts

| Script | `src` packages imported |
|--------|-------------------------|
| analyze_ablation.py | analysis, data, features, train, utils |
| build_features.py | data, features, utils |
| build_panel.py | data, utils |
| compare_models.py | analysis, data, utils |
| evaluate_test.py | data, eval, features, train, utils |
| report_env.py | data, utils |
| run_ablation.py | analysis, data, features, train, utils |
| run_analysis.py | analysis, data, utils |
| run_audit.py | data, utils |
| run_baseline.py | analysis, data, eval, models, utils |
| run_grid.py | analysis, data, train, utils |
| run_seeds.py | analysis, data, train, utils |
| select_subset.py | data, utils |
| summarize_test.py | analysis, data, train, utils |
| train.py | data, features, train, utils |

Every script imports `data` and `utils`. The project root path
(`PROJECT_ROOT`) is defined in `src/data/load.py` and imported by `analysis`,
`eval`, `features`, `models`, `train` and `utils`, which explains part of the
fan-in of `data` (6).

## 3. Complexity

Cyclomatic complexity (`radon cc`), rank A = 1-5, B = 6-10, C = 11-20.

| Scope | Blocks | Average CC | A | B | C |
|-------|-------:|-----------:|--:|--:|--:|
| `src/` | 294 | 2.49 (A) | 274 | 18 | 2 |
| `scripts/` | 86 | 3.80 (A) | 67 | 14 | 5 |

Ten most complex functions, `src/` and `scripts/` together:

| # | Function | Location | CC |
|--:|----------|----------|---:|
| 1 | `write_report` | `scripts/run_audit.py:370` | 20 (C) |
| 2 | `main` | `scripts/evaluate_test.py:115` | 17 (C) |
| 3 | `train_model` | `src/train/trainer.py:159` | 13 (C) |
| 4 | `run_audit` | `scripts/run_audit.py:188` | 13 (C) |
| 5 | `run_backtest` | `src/eval/backtest.py:232` | 12 (C) |
| 6 | `summary_table` | `scripts/analyze_ablation.py:66` | 12 (C) |
| 7 | `plot_scores` | `scripts/analyze_ablation.py:146` | 11 (C) |
| 8 | `validate_predictions` | `src/eval/metrics.py:158` | 10 (B) |
| 9 | `plot_grouped_bars` | `src/analysis/figures.py:210` | 10 (B) |
| 10 | `main` | `scripts/run_grid.py:88` | 10 (B) |

Ten most complex functions of `src/` only: `train_model` 13,
`run_backtest` 12, `validate_predictions` 10, `plot_grouped_bars` 10,
`plot_holiday_windows` 9, `plot_heatmaps` 9, `FeaturePipeline.transform` 8,
`feature_changes` 8, `apply_overrides` 7, `evaluation_plan` 7.

### Maintainability index

`radon mi`, mean over the non-empty modules (higher is better; every module is
rank A, i.e. above 19).

| Scope | Modules | Mean MI | Lowest module |
|-------|--------:|--------:|---------------|
| analysis | 6 | 63.4 | figures.py 37.3 |
| data | 9 | 68.2 | audit.py 54.5 |
| eval | 2 | 49.2 | backtest.py 44.1 |
| features | 1 | 37.5 | build.py 37.5 |
| models | 7 | 69.9 | lgbm.py 46.1 |
| train | 4 | 61.2 | trainer.py 43.4 |
| utils | 4 | 83.8 | runinfo.py 56.1 |
| **src** | **33** | **66.6** | features/build.py 37.5 |
| scripts | 15 | 55.1 | run_audit.py 28.2, run_analysis.py 28.5 |

## 4. Tests and coverage

`pytest -q --cov=src`: **292 passed, 1 failed** in 105 s.

The failing test is `tests/test_runinfo.py::test_git_state_reads_the_repository`:
the repository has just been initialised and has no commit yet, so
`git rev-parse HEAD` fails and `git_state()` returns `"unknown"`. The test runs
only inside a git checkout and is expected to pass after the first commit.
No test depends on the written report or the slides.

Statement coverage of `src/`: **86%** (2,315 statements, 328 missed).

| Module | Stmts | Miss | Cover | Reason for the gap |
|--------|------:|-----:|------:|--------------------|
| `analysis/figures.py` | 175 | 175 | 0% | used only by scripts, no test |
| `models/lgbm.py` | 135 | 73 | 46% | the LightGBM tests run in a child process (`tests/lgbm_worker.py`) that coverage does not trace |
| `train/run.py` | 41 | 10 | 76% | model selection and run entry point |
| `train/launch.py` | 43 | 9 | 79% | result-file readers |
| every other module | 1,921 | 61 | 97% | |

## 5. Saved models

`models/` holds 57 trained neural networks (44 GRU, 13 Transformer), each with
`best.pt` (weights), `config.yaml` and the scalers it was trained with, plus
the shared scalers in `models/scalers/` (category encoder, covariate scaler,
target scaler).

| Group | Runs |
|-------|-----:|
| Selection runs (`gru_A`, `gru_B`, `transformer_B`) | 3 |
| Seed repeats (`gru_B_seed*`, `transformer_B_seed*`) | 6 |
| Grid search (`gru_B_grid1-6`, `transformer_B_grid1-6`) | 12 |
| Feature ablations (`*_ablation_seed*`) | 27 |
| Final refits on train + validation (`*_refit_seed{42,123,2026}`) | 9 |

Final refits: `gru_A`, `gru_B` and `transformer_B`, three seeds each.

**No LightGBM model is saved.** `src/models/lgbm.py` writes only a training
summary CSV; there is no booster file (`.txt`, `.pkl`, `.joblib`) anywhere in
the project. The LightGBM forecasts can be reproduced only by refitting from
`configs/final/lgbm.yaml`; the stored LightGBM metrics and predictions in
`results/` are the reference for them.

## 6. Audit problems, checked against the code

Labels P1-P6 below name audit problems; they are unrelated to the modelling
principles P1-P7 of `docs/decisions.md`.

| ID | Problem | Status | Evidence |
|----|---------|--------|----------|
| P1 | Model chosen by a hard-coded `if` on its name | Confirmed | `src/train/run.py:48` `make_forecaster()`; `:57` `if model_config["model"]["name"] == LIGHTGBM:` returns `LightGBMForecaster` (`:58`), otherwise falls through to `NeuralForecaster` (`:68`). Naive baselines are built separately in `src/train/refit.py:23`. Adding a model means editing this function. |
| P2 | Dependency cycles models <-> eval and models <-> train | Confirmed, and wider | C1 and C2 above (`src/models/lgbm.py:23`, `src/eval/backtest.py:28`, `src/models/neural.py:35`, `src/train/run.py:19`, `src/train/refit.py:22-23`). The cycles extend to `analysis` (C4) and a second component exists, data <-> utils (C5). |
| P3 | Inverted dependencies | Confirmed | `src/utils/runinfo.py:19` (utils -> data, for `PROJECT_ROOT`); `src/train/trainer.py:28` (train -> analysis, plotting style). Related: `src/eval/metrics.py:18` imports `BASE_CONFIG_PATH` from `data.load`, so the metrics depend on the data loader for a path. |
| P4 | File I/O mixed with logic | Confirmed (9 of 9), plus 3 more | `data/load.py:86` (`read_csv`), `data/panel.py:37` (`read_parquet`), `eval/backtest.py:182,371` (`read_csv`, `to_csv`), `models/lgbm.py:274` (`to_csv`), `models/neural.py:185,199` (`to_csv`, config `write_text`), `train/launch.py:93,99,106` (`read_csv`), `train/trainer.py:252` (`torch.save`) and the training log and figure, `utils/config.py:26` (YAML `open`), `utils/runinfo.py:131,138` (registry CSV). Not listed in the audit but also doing I/O: `features/build.py:429-446` (scaler JSON save/load), `analysis/figures.py:28,205,347` (`savefig`), `analysis/diagnostics.py:42` (file existence check). |
| P5 | Monolithic training loop, side effects as optional parameters | Confirmed | `src/train/trainer.py:159-260`, `train_model()`: 102 lines, CC 13, with `checkpoint_path`, `log_path`, `figure_path` and `figure_dpi` keyword parameters (`:165-168`); checkpoint at `:251-252`, log at `:254`, figure via `plt.subplots` at `:265`. |
| P6 | Business logic in scripts | Confirmed | `scripts/run_audit.py` 709 lines, 13 functions (`run_audit` CC 13, `write_report` CC 20, five plotting functions); `scripts/run_analysis.py` 718 lines, 15 functions (slice, holiday, promotion, failure and residual analyses). Both have MI about 28, the lowest in the project. `scripts/evaluate_test.py:115` `main` (CC 17) and `scripts/analyze_ablation.py` (CC 12 and 11) show the same pattern on a smaller scale. |

Also missing at the baseline: dependency rules enforced by tests, a unified
command-line entry point, a REST API, a container image and architecture
documentation (`docs/architecture/adr/` is empty).

## 7. How to reproduce the measurements

```bash
source .venv/bin/activate
pytest -q --cov=src --cov-report=term
radon raw -s src scripts
radon cc -a -s src
radon cc -a -s scripts
radon mi -s src scripts
```

The package import table and the cycles come from parsing the `import` and
`from ... import` statements of every module under `src/` with Python's `ast`
module and computing the strongly connected components of the package graph.
