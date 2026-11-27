# Domain layer and dependency cycles: plan

Goal: no dependency cycle between packages at any depth, and a domain core
that imports no framework (pandas and numpy allowed) and touches no file,
both enforced by import-linter contracts that run in the test suite. The
golden master (ADR 0001) stays green after every sub-step.

Scope: a structural move only. Every function keeps its body; the only code
edits are import lines, three small splits of mixed modules and one
signature change, all listed below. No design pattern is introduced in this
step.

## 1. Target package layout

```
src/
  domain/            forecasting concepts and rules: pandas, numpy, stdlib only
  application/       use cases and analyses that orchestrate the domain
  infrastructure/    adapters: PyTorch, LightGBM, files, git, plots, configs
    torch/           networks, training loop, dataset, device, seed
    plotting/        Matplotlib style and figures
  interfaces/        entry points (process launcher now; CLI and API later)
```

Intermediate dependency rule (this step):
`interfaces -> application -> infrastructure -> domain`, every layer allowed
to import only the layers below it.

The final rule of the target architecture is
`interfaces -> application -> domain <- infrastructure`, where application never
imports infrastructure. Getting there needs ports (Repository, Factory +
Registry, Observer), so it is the job of the patterns step. This step leaves
exactly 9 application -> infrastructure module dependencies (table in
section 3.4), the measurable starting point for that step. The ordering
infrastructure below application is the classic layered architecture: every
layer still depends only downward, and it is already acyclic.

### Module table

All 36 non-empty modules of `src/`. "Move" = file moved as it is (imports
updated); "Split" = symbols shared between two targets.

| Current module | Action | Target | Notes |
|----------------|--------|--------|-------|
| `data/schema.py` | Move | `domain/schema.py` | column specs and availability labels |
| `data/split.py` | Move | `domain/periods.py` | periods, test lock, origins |
| `data/windows.py` | Move | `domain/windows.py` | `SeriesArrays`, window building (numpy) |
| `data/clean.py` | Move | `domain/cleaning.py` | panel rules (closures, holidays, calendar) |
| `data/audit.py` | Move | `domain/audit.py` | data-quality statistics |
| `data/subset.py` | Move | `domain/subset.py` | subset selection rules |
| `eval/metrics.py` | Move + signature | `domain/metrics.py` | `max_horizon` becomes required (no config read, see 2.6) |
| `models/naive.py` | Move | `domain/baselines.py` | seasonal baselines, pure pandas implementations of the port |
| `models/base.py` | Split | `domain/forecaster.py`: `Forecaster`, `FORECAST_COLUMNS`; `infrastructure/torch/dims.py`: `ModelDims` | `ModelDims` is used only by the networks |
| `features/build.py` | Split | `domain/features.py`: specs, scalers, encoder, `FeaturePipeline` fit/transform, `arrays_*`, `max_lag_days`; `infrastructure/feature_store.py`: `save_pipeline`, `load_pipeline` (were `FeaturePipeline.save` / `.load`); `infrastructure/config.py`: `FEATURES_CONFIG_PATH`, `load_feature_config` | removes JSON file access and the project-root path from the domain |
| `eval/backtest.py` | Split | `domain/evaluation.py`: `BacktestResult`, column lists, `cut_inputs`, `check_forecast`, `attach_actuals`, `train_mase_scales`, `score_table`, `group_table`, constants; `application/backtest.py`: `run_backtest`, `write_results`, `baseline_wape`, `best_naive_wape`, `fill_best_naive_gain` | the harness's rules become domain; the orchestration with files stays one use case |
| `utils/config.py` | Split | `domain/configuration.py`: `config_hash`, `apply_overrides`; `infrastructure/config.py`: `load_config`, `parse_override` | hashing and overrides are pure dict operations; `parse_override` parses its value as YAML, so it stays with the YAML reader (found in 2.2) |
| `data/load.py` | Split | `infrastructure/paths.py`: `PROJECT_ROOT`, `BASE_CONFIG_PATH`; `infrastructure/raw_data.py`: `load_raw`, `raw_dir_from_config`, `FORBIDDEN_FILES` | breaks C5 |
| `data/panel.py` | Move | `infrastructure/panel_store.py` | the only reader of the panel file (test lock) |
| `data/dataset.py` | Move | `infrastructure/torch/dataset.py` | PyTorch `Dataset` |
| `models/blocks.py` | Move | `infrastructure/torch/blocks.py` | |
| `models/gru.py` | Move | `infrastructure/torch/gru.py` | |
| `models/transformer.py` | Move | `infrastructure/torch/transformer.py` | |
| `models/neural.py` | Move | `infrastructure/torch/neural.py` | adapter of the port |
| `train/trainer.py` | Move | `infrastructure/torch/trainer.py` | breaks C2 (same package as `neural.py`) |
| `utils/device.py` | Move | `infrastructure/torch/device.py` | |
| `utils/seed.py` | Move | `infrastructure/torch/seed.py` | imports torch |
| `models/lgbm.py` | Move | `infrastructure/lgbm.py` | adapter of the port |
| `utils/runinfo.py` | Move | `infrastructure/run_registry.py` | registry CSV, git, environment |
| `analysis/style.py` | Move | `infrastructure/plotting/style.py` | Matplotlib; breaks C4 |
| `analysis/figures.py` | Move | `infrastructure/plotting/figures.py` | Matplotlib |
| `analysis/selection.py` | Move | `application/analysis/selection.py` | |
| `analysis/holdout.py` | Move | `application/analysis/holdout.py` | |
| `analysis/diagnostics.py` | Move | `application/analysis/diagnostics.py` | keeps `load_analysis_panel` (calls `load_panel`) |
| `analysis/ablation.py` | Split | `application/analysis/ablation.py`; `ABLATION_CONFIG_PATH`, `ABLATION_DIR` -> `infrastructure/paths.py` | |
| `train/run.py` | Split | `application/training.py`: `RunOutcome`, `run_name_for`, `training_summary`, `train_and_evaluate`; `infrastructure/model_configs.py`: `MODEL_CONFIG_DIR`, `LIGHTGBM`, `TRAINABLE_MODELS`, `load_model_config`; `infrastructure/model_factory.py`: `make_forecaster` | the if/else of `make_forecaster` (P1) is moved, not changed; its imports stay lazy |
| `train/launch.py` | Split | `interfaces/launch.py`: `launch_run`, `has_results`, `read_metrics`, `read_summary`, `registered_seconds`, `TRAIN_SCRIPT`, `PERIOD`; `infrastructure/model_configs.py`: `FINAL_CONFIG_DIR`, `FROZEN_ONLY_KEYS`, `frozen_overrides` | `launch_run` starts `scripts/train.py` in a new process |
| `train/refit.py` | Move | `application/refit.py` | `TEST_CONFIG_PATH` -> `infrastructure/paths.py` |

After the last sub-step the old packages `analysis`, `data`, `eval`,
`features`, `models`, `train` and `utils` are deleted. `scripts/` stays where
it is; its business logic (P6) moves in the use-case and CLI step.

### Simulated result

Every import statement of the current code was replayed against this table,
symbol by symbol for the split modules, both for the end state and for the
state after each sub-step of section 4 (modules not yet moved keep their old
package):

- layer edges: application -> domain 21 uses, application -> infrastructure
  14, infrastructure -> domain 30, interfaces -> infrastructure 2; no upward
  edge once `validate_predictions` stops reading the config (2.6);
- cycles: none at the layer level, at the sub-package level or at the module
  level;
- intermediate states: no cycle between an old and a new package at any
  sub-step; the old cycles disappear as listed in section 4.

## 2. How each cycle is broken

The cycles are those of `00_baseline.md`, section 2.

### C1 eval <-> models

| Import today | After |
|--------------|-------|
| `src/eval/backtest.py:28` `from src.models.base import FORECAST_COLUMNS, Forecaster` | `src/domain/evaluation.py`: `from src.domain.forecaster import FORECAST_COLUMNS, Forecaster`; `src/application/backtest.py`: `from src.domain.forecaster import Forecaster` |
| `src/models/lgbm.py:23` `from src.eval.metrics import wape` | `src/infrastructure/lgbm.py`: `from src.domain.metrics import wape` |

The port and the metrics are both domain; the harness is split between
domain (rules) and application (orchestration); LightGBM is an adapter.
Nothing points back up.

### C2 models <-> train

| Import today | After |
|--------------|-------|
| `src/models/neural.py:35` `from src.train.trainer import (TrainingResult, TrainingSettings, make_wape_evaluator, train_model)` | `from src.infrastructure.torch.trainer import (...)`, same package |
| `src/train/refit.py:22-23` `from src.models.base import Forecaster`; `from src.models.naive import SeasonalMean, SeasonalNaive` | `src/application/refit.py`: `from src.domain.forecaster import Forecaster`; `from src.domain.baselines import SeasonalMean, SeasonalNaive` |
| `src/train/run.py:19` `from src.models.base import Forecaster` | `src/application/training.py`: `from src.domain.forecaster import Forecaster` |
| `src/train/run.py:58, 68` lazy `from src.models.lgbm import LightGBMForecaster`, `from src.models.neural import NeuralForecaster` | `src/infrastructure/model_factory.py`, still lazy: `from src.infrastructure.lgbm import LightGBMForecaster`, `from src.infrastructure.torch.neural import NeuralForecaster` |

The training loop and the network adapter belong together (PyTorch). The
use cases that pick and score a model sit above them.

### C3 models -> train -> eval -> models

Broken in sub-step 2.4 together with C1: once `eval.metrics` and
`models.base` are domain, `eval` no longer reaches `models`. The remaining
links become downward edges:
`src/train/trainer.py:30` `from src.eval.metrics import wape` becomes
`src/infrastructure/torch/trainer.py`: `from src.domain.metrics import wape`;
`src/train/refit.py:21` and `src/train/run.py:18`
`from src.eval.backtest import BacktestResult, run_backtest` become
`from src.domain.evaluation import BacktestResult` and
`from src.application.backtest import run_backtest`.

### C4 train -> analysis -> eval -> models -> train

Broken in sub-step 2.4, when `analysis.ablation` imports `wape` from the
domain instead of `eval`; no pattern is needed. In 2.7 the trainer's style
import becomes an edge inside infrastructure:

| Import today | After |
|--------------|-------|
| `src/train/trainer.py:28` `from src.analysis.style import model_color, style_axes` | `from src.infrastructure.plotting.style import model_color, style_axes` (infrastructure -> infrastructure) |
| `src/analysis/ablation.py:13` `from src.eval.metrics import wape` | `src/application/analysis/ablation.py`: `from src.domain.metrics import wape` |

`plotting` imports nothing from `torch`, so `infrastructure.torch ->
infrastructure.plotting` is one-way. The training loop still draws its own
figure (P5); taking the figure out of `train_model` is the Observer step.

### C5 data <-> utils

| Import today | After |
|--------------|-------|
| `src/data/load.py:10` `from src.utils.config import load_config` | `src/infrastructure/raw_data.py`: `from src.infrastructure.config import load_config` |
| `src/utils/runinfo.py:19` `from src.data.load import PROJECT_ROOT` | `src/infrastructure/run_registry.py`: `from src.infrastructure.paths import PROJECT_ROOT` |

`infrastructure/paths.py` imports nothing from `src`, so the project root is
a leaf every adapter can use.

### 2.6 Other dependencies removed from the domain

- `src/eval/metrics.py:18-19` (`BASE_CONFIG_PATH`, `load_config`): used only
  at line 173, where `validate_predictions` reads `output_length` from
  configs/base.yaml when `max_horizon` is not given. `max_horizon` becomes a
  required argument of `validate_predictions` and `metrics_by_horizon`. All
  production callers already pass it (`src/eval/backtest.py:209, 226, 291`,
  `src/eval/metrics.py:222`); 10 calls in `tests/test_metrics.py` gain
  `max_horizon=28`. Forecasts and scores are unchanged.
- `src/features/build.py:23, 27, 29` (`PROJECT_ROOT`, `load_config`,
  `FEATURES_CONFIG_PATH`) and `FeaturePipeline.save` / `.load` (JSON files):
  moved to infrastructure as listed above; callers
  (`src/models/neural.py:_save_run`, `tests/golden_neural.py`,
  `tests/test_features.py`) call `save_pipeline` / `load_pipeline`.
- `src/eval/backtest.py:19` (`PROJECT_ROOT`) and `:30` (`append_run`): only
  `run_backtest` and the CSV helpers use them, and those go to application.

## 3. Import-linter contracts

Stored in `.importlinter` at the project root; `tests/test_architecture.py`
runs them through import-linter's Python entry point and fails on any broken
contract (skipped when import-linter is not installed, since it is a
development tool of `requirements-dev.txt`).

```ini
[importlinter]
root_package = src
include_external_packages = True

[importlinter:contract:layers]
name = Layers: interfaces > application > infrastructure > domain
type = layers
containers = src
layers =
    interfaces
    application
    infrastructure
    domain
exhaustive = true

[importlinter:contract:acyclic]
name = No dependency cycle between sibling packages, at any depth
type = acyclic_siblings
ancestors =
    src

[importlinter:contract:domain-pure]
name = Domain: no framework, no file or process access
type = forbidden
source_modules =
    src.domain
forbidden_modules =
    torch
    lightgbm
    sklearn
    matplotlib
    yaml
    pyarrow
    pathlib
    os
    io
    csv
    shutil
    glob
    subprocess

[importlinter:contract:frameworks-in-adapters]
name = Application and interfaces: no direct import of an ML or plotting framework
type = forbidden
source_modules =
    src.application
    src.interfaces
forbidden_modules =
    torch
    lightgbm
    matplotlib
allow_indirect_imports = true
```

(`allow_indirect_imports` was added in sub-step 2.8: forbidden contracts follow
indirect chains, and under the intermediate rule every use case reaches a
framework through the model factory. The simulation of section 1 checked
layers and cycles only, so it did not show this.)

Notes:

- `exhaustive = true` fails if a top-level package of `src/` is not a
  declared layer, so the old packages cannot survive unnoticed.
- `acyclic_siblings` checks every package against its siblings
  (`domain.*`, `infrastructure.*`, ...). On the current code it reports
  exactly the four cycle edges of the baseline (analysis -> eval,
  eval -> models, models -> train, utils -> data).
- Forbidden contracts also follow indirect chains, and import-linter checks
  standard-library modules too (verified: it reports
  `src.eval.metrics -> src.utils.config -> pathlib`). `json` stays allowed in
  the domain: `config_hash` serialises a dict before hashing it and touches
  no file. `logging`, `warnings`, `math`, `dataclasses` and `typing` stay
  allowed.
- `frameworks-in-adapters` keeps the OpenMP rule visible: only
  infrastructure loads PyTorch or LightGBM, and `make_forecaster` keeps its
  lazy imports (checked by `tests/test_lgbm.py::test_running_lightgbm_does_not_import_pytorch`).

### 3.4 Application -> infrastructure dependencies left after this step

| From | To | Symbols | Removed by |
|------|----|---------|-----------|
| `application.backtest` | `infrastructure.run_registry` | `append_run` | Repository (RunRegistry port) |
| `application.backtest` | `infrastructure.paths` | `PROJECT_ROOT` (default results dir) | Repository |
| `application.training` | `infrastructure.paths` | `PROJECT_ROOT` | Repository |
| `application.refit` | `infrastructure.model_factory` | `make_forecaster` | Factory + Registry (P1) |
| `application.refit` | `infrastructure.model_configs` | `load_model_config`, `frozen_overrides`, `FINAL_CONFIG_DIR`, `LIGHTGBM` | Builder / config repository |
| `application.refit` | `infrastructure.config` | `load_config` | config repository |
| `application.refit` | `infrastructure.paths` | `PROJECT_ROOT` | config repository |
| `application.refit` | `infrastructure.run_registry` | `require_clean_worktree`, `tags_at_head` | RunRegistry port |
| `application.analysis.diagnostics` | `infrastructure.panel_store` | `load_panel` | PanelRepository |

(`application.training` also calls `make_forecaster` and
`load_model_config`; they are counted with the refit rows above because
the same ports remove them.)

## 4. Sub-steps

Each sub-step is one commit. After each one: `ruff check`, `ruff format`,
`lint-imports` and the full suite `pytest -m ""` (golden master included, the
fixtures are never rebuilt in this step).

| # | Content | Contracts active after it |
|---|---------|---------------------------|
| 2.1 | Empty packages `domain`, `application`, `infrastructure` (+ `torch`, `plotting`), `interfaces`; `.importlinter`; `tests/test_architecture.py`. The layers and acyclic contracts start with the four new packages only (no exhaustive flag), the purity contracts apply to the empty domain. | domain-pure, frameworks-in-adapters, layers over the new packages |
| 2.2 | Leaves of infrastructure: `paths.py`, `config.py` (`load_config`), `raw_data.py`, `run_registry.py`; `domain/configuration.py` (`config_hash`, `apply_overrides`). Removes `data/load.py`, `utils/config.py`, `utils/runinfo.py`. **Breaks C5.** | + acyclic over `src`, with the 3 remaining cycle edges (analysis -> eval, eval -> models, models -> train) accepted through `ignore_imports` |
| 2.3 | Domain data modules: `schema`, `periods`, `windows`, `audit`, `cleaning`, `subset`; `infrastructure/panel_store.py`. Removes `src/data/` except `dataset.py`. | same |
| 2.4 | `domain/metrics.py` (required `max_horizon`), `domain/forecaster.py`, `domain/baselines.py`, `infrastructure/torch/dims.py`. **Breaks C1, C3 and C4** (`eval.metrics` and `models.base` leave the cycle). | acyclic: only models -> train still accepted |
| 2.5 | `domain/features.py`, `infrastructure/feature_store.py`, `load_feature_config` in `infrastructure/config.py`. Removes `src/features/`. | same |
| 2.6 | `domain/evaluation.py` + `application/backtest.py`; `infrastructure/lgbm.py`. Removes `src/eval/`. | same |
| 2.7 | `infrastructure/torch/*` (dataset, blocks, gru, transformer, neural, trainer, device, seed), `infrastructure/plotting/*`. **Breaks C2** (the last cycle). | acyclic with no accepted edge |
| 2.8 | `application/training.py`, `application/refit.py`, `application/analysis/*`, `infrastructure/model_configs.py`, `infrastructure/model_factory.py`, `interfaces/launch.py`. Deletes the old packages. | all four contracts, `exhaustive = true`, no `ignore_imports` |
| 2.9 | Measurements redone as in `00_baseline.md` (import graph, cycles, radon, coverage) in `docs/architecture/01_layers.md`; package diagram (Mermaid); ADR 0002 (layering and the intermediate rule); ADR 0003 (pandas and numpy allowed in the domain); updated `docs/architecture/decision_log.md`. | |

Within a sub-step the order is: create the new module by moving the file
(`git mv` where the module moves whole, so history follows), update every
import, delete the old module, run the checks.

### Keeping scripts and tests working

Recommendation: **update the imports directly, no compatibility
re-exports.**

- Re-export modules left in the old packages (for example `src/eval/metrics.py`
  doing `from src.domain.metrics import *`) would keep the old packages in the
  import graph: `src.eval` would import from both `src.domain` and
  `src.application`, the exhaustive layers contract could not pass, and
  the shims would hide the cycles the step is meant to remove.
- Two import paths for one symbol break `monkeypatch.setattr` silently:
  patching the name in the shim does not patch the module that uses it
  (`tests/test_diagnostics.py:91` and `tests/test_ablation.py:219` patch module
  attributes).
- The package is not installed or published; the only importers are
  `scripts/` (84 import lines in 15 files) and `tests/` (103 lines in 28
  files). The edit is mechanical: one rename table per sub-step applied by a
  small script, then checked by ruff (F401, F811, F821), the full suite and
  the golden master.
- The cost, larger diffs, is limited by the sub-steps: each commit touches
  only the importers of the modules it moves.

Not plain imports, so they are updated by hand and listed in each sub-step:

- code strings run in a subprocess: `tests/test_lgbm.py:147`
  (`import src.train.run`, `import src.models.lgbm`), `tests/test_refit.py:309-310`;
- the logger name in `tests/test_panel.py:44` (`logger="src.data.panel"`);
  logger names follow the module path;
- comments that name modules: `configs/features.yaml` (2), and the module
  paths quoted in `docs/protocol.md` (5), `docs/analysis_notes.md` (2),
  `docs/data_card.md` (1, written by `scripts/build_panel.py` and checked
  by `tests/test_data_card.py`, so text and script change together or not
  at all). `docs/decisions.md` is a historical log and is left as it is.

## 5. Risks and what this step does not change

### Risks

| Risk | Mitigation |
|------|------------|
| A moved module is imported under its old name somewhere not covered by a test (a script path rarely run). | ruff F401/F821 on every file; `python -c "import scripts.X"` is not possible (scripts are not a package), so each script is also run with `--help` after its imports change. |
| PyTorch gets imported in the LightGBM process through a new import chain (OpenMP clash). | `frameworks-in-adapters` contract; `test_running_lightgbm_does_not_import_pytorch`; `make_forecaster` keeps lazy imports. |
| `FeaturePipeline.save/load` turned into functions changes the saved JSON. | The functions keep the same bodies; the golden test restores every network through `load_pipeline`, and a test compares a save/load round trip with the files in `models/gru_B/scalers/`. |
| Logger names change (`src.eval.backtest` -> `src.application.backtest`). | Only one test filters by logger name; no log file is parsed by any script. |
| Mixed diffs (move + edit) hide a change of behaviour. | Moves with `git mv` and import edits only; the three splits copy whole functions; the golden master compares forecasts exactly. |
| `ignore_imports` of 2.2 to 2.6 outlives its purpose. | `unmatched_ignore_imports_alerting` stays at `error`, so an accepted edge that no longer exists fails the contract; 2.8 requires an empty list. |

### Not changed in this step

- No forecast, metric, feature, split, hyperparameter or config value; the
  golden fixtures are not rebuilt.
- No design pattern: `make_forecaster` keeps its if/else (P1); the file I/O of
  `run_backtest`, the adapters and the training loop stays where it is (P4);
  `train_model` keeps its optional checkpoint, log and figure parameters (P5);
  the scripts keep their logic and stay in `scripts/` (P6).
- No CLI, API or container; no change to the command-line options of any
  script.
- `docs/decisions.md`, `results/`, `models/` and `data/` are left untouched.
