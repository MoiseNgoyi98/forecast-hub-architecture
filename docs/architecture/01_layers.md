# Layers: the architecture after the domain and cycle restructuring

Measured on 2026-11-27 on the code of the layered layout, with the same tools
and settings as `00_baseline.md`. No forecast, metric or configuration value
changed: the golden master (ADR 0001) passed after every move. Decisions:
ADR 0002 (layers and the intermediate dependency rule), ADR 0003 (pandas and
numpy in the domain); the plan and its sub-steps are in `step2_plan.md`.

## 1. Layout

```
src/
  domain/            12 modules  forecasting rules: pandas, numpy, stdlib only
  application/        3 modules  use cases: backtest, training, refit
    analysis/         4 modules  analyses of stored results
  infrastructure/     9 modules  files, configs, run registry, model factory, LightGBM
    torch/            9 modules  networks, training loop, dataset, device, seed
    plotting/         2 modules  Matplotlib style and figures
  interfaces/         1 module   process launcher (one run per process)
```

| Package | Files | Lines | SLOC |
|---------|------:|------:|-----:|
| domain | 13 | 2,498 | 1,658 |
| application | 4 | 520 | 356 |
| application.analysis | 5 | 731 | 469 |
| infrastructure | 10 | 921 | 624 |
| infrastructure.torch | 10 | 959 | 713 |
| infrastructure.plotting | 3 | 534 | 454 |
| interfaces | 2 | 85 | 58 |
| **total** | **47** | **6,248** | **4,332** |

Files include the `__init__.py` of each package. Compared with the baseline
(40 files, 6,133 lines, 4,282 SLOC), the 115 extra lines are package
docstrings, the docstrings of the split modules and their import blocks; no
function was added or removed (294 functions and classes, as before).

| Module | Comes from |
|--------|------------|
| `domain/schema`, `periods`, `windows`, `audit`, `cleaning`, `subset` | `data/schema`, `split`, `windows`, `audit`, `clean`, `subset` |
| `domain/metrics`, `forecaster`, `baselines` | `eval/metrics`, `models/base` (port), `models/naive` |
| `domain/features` | `features/build` (without file access and config loading) |
| `domain/evaluation` | `eval/backtest` (harness rules) |
| `domain/configuration` | `utils/config` (`config_hash`, `apply_overrides`) |
| `application/backtest` | `eval/backtest` (the run, result files, registry entry) |
| `application/training`, `refit` | `train/run` (use case part), `train/refit` |
| `application/analysis/*` | `analysis/ablation`, `diagnostics`, `holdout`, `selection` |
| `infrastructure/paths`, `config`, `raw_data`, `run_registry` | `data/load`, `utils/config`, `utils/runinfo` |
| `infrastructure/panel_store`, `feature_store` | `data/panel`, `FeaturePipeline.save/load` |
| `infrastructure/model_configs`, `model_factory` | `train/run`, `train/launch` (config files, `make_forecaster`) |
| `infrastructure/lgbm`, `torch/*`, `plotting/*` | `models/*`, `train/trainer`, `data/dataset`, `utils/device`, `utils/seed`, `analysis/style`, `analysis/figures` |
| `interfaces/launch` | `train/launch` (process launcher) |

## 2. Dependencies

### Between layers

| From \ To | domain | infrastructure | application |
|-----------|-------:|---------------:|------------:|
| application | 15 | 11 | |
| infrastructure | 18 | | |
| interfaces | | 1 | |

Import statements per pair of layers; every edge points down the order
`interfaces > application > infrastructure > domain`, and the domain imports
no other layer. 45 statements cross a layer boundary (baseline: 54 statements
between 7 packages that had no order at all).

```mermaid
flowchart TB
    subgraph interfaces
        launch
    end
    subgraph application
        training
        refit
        backtest
        analysis["analysis/*"]
    end
    subgraph infrastructure
        model_factory --> model_configs
        model_factory -.lazy.-> lgbm
        model_factory -.lazy.-> torch["torch/*"]
        torch --> feature_store
        torch --> plotting["plotting/*"]
        stores["paths, config, raw_data,<br/>panel_store, run_registry"]
    end
    subgraph domain
        rules["schema, periods, windows, features,<br/>evaluation, metrics, forecaster,<br/>baselines, configuration, audit,<br/>cleaning, subset"]
    end
    launch --> model_configs
    training --> model_factory
    refit --> model_factory
    backtest --> stores
    analysis --> stores
    application --> domain
    infrastructure --> domain
```

### Inside infrastructure

| Module | Imports from infrastructure |
|--------|-----------------------------|
| `config`, `lgbm`, `panel_store`, `raw_data`, `run_registry` | `paths` (and `config` for `raw_data`) |
| `model_configs` | `config`, `paths` |
| `model_factory` | `model_configs`; `lgbm` and `torch.neural` lazily, inside the function |
| `torch.neural` | `feature_store`, `paths`, `torch.*` |
| `torch.trainer` | `plotting.style`, `torch.dataset`, `torch.device`, `torch.seed` |
| `plotting.figures` | `plotting.style` |

`paths` imports nothing from `src`. The chain `model_factory -> torch.neural
-> paths / feature_store` goes one way: no module of `torch` or `plotting`
imports the model factory.

### Cycles

| | Baseline | Now |
|-|---------:|----:|
| Strongly connected groups of packages | 2 | 0 |
| Elementary cycles between packages | 5 (C1 to C5) | 0 |
| Cycles between modules | not measured | 0 |
| `acyclic_siblings` edges to remove (import-linter) | 4 | 0 |

Checked two ways: `lint-imports` (contract `acyclic_siblings` over `src`, every
depth, no ignored import) and a strongly-connected-components search over the
module graph built from the AST. When the direct modules of `infrastructure`
are drawn as one box and `torch` as another, the boxes point at each other
(`model_factory -> torch.neural`, `torch.neural -> paths`); between the actual
modules the path is one-way, as the table above shows.

| Cycle | Removed in | By |
|-------|-----------|----|
| C5 data <-> utils | 2.2 | project paths in a leaf module `infrastructure/paths.py` |
| C1 eval <-> models | 2.4 | port and metrics in the domain |
| C3 models -> train -> eval -> models | 2.4 | same |
| C4 train -> analysis -> eval -> models -> train | 2.4 | `ablation` imports `wape` from the domain; 2.7 makes the style import internal to infrastructure |
| C2 models <-> train | 2.7 | network adapter and training loop in `infrastructure/torch` |

### Application -> infrastructure: the work left for the patterns step

Under the intermediate rule (ADR 0002) the use cases may still import
infrastructure. These 11 module dependencies are what the patterns step
removes:

| From | To | Symbols | Pattern that removes it |
|------|----|---------|-------------------------|
| `application.backtest` | `infrastructure.run_registry` | `append_run` | Repository (run registry port) |
| `application.backtest` | `infrastructure.paths` | `PROJECT_ROOT` | Repository (result store) |
| `application.training` | `infrastructure.model_factory` | `make_forecaster` | Factory + Registry |
| `application.training` | `infrastructure.model_configs` | `load_model_config` | Builder / config repository |
| `application.training` | `infrastructure.paths` | `PROJECT_ROOT` | Repository |
| `application.refit` | `infrastructure.model_factory` | `make_forecaster` | Factory + Registry |
| `application.refit` | `infrastructure.model_configs` | `FINAL_CONFIG_DIR`, `LIGHTGBM`, `frozen_overrides`, `load_model_config` | Builder / config repository |
| `application.refit` | `infrastructure.config` | `load_config` | config repository |
| `application.refit` | `infrastructure.paths` | `PROJECT_ROOT` | config repository |
| `application.refit` | `infrastructure.run_registry` | `require_clean_worktree`, `tags_at_head` | run registry port |
| `application.analysis.diagnostics` | `infrastructure.panel_store` | `load_panel` | PanelRepository |

## 3. Dependency contracts

`.importlinter`, run by `tests/test_architecture.py` in a separate process
(import-linter reconfigures logging):

| Contract | Rule | Status |
|----------|------|--------|
| Layers | `interfaces > application > infrastructure > domain`, exhaustive over `src` (any other top-level package fails) | kept |
| Domain purity | `src.domain` imports no torch, lightgbm, sklearn, matplotlib, yaml, pyarrow, pathlib, os, io, csv, shutil, glob or subprocess, directly or indirectly | kept |
| Frameworks in adapters | `src.application` and `src.interfaces` import no torch, lightgbm or matplotlib directly | kept |
| Acyclic siblings | no cycle between sibling packages at any depth of `src`, no ignored import | kept |

Each contract was shown to fail on a probe: a domain module importing torch,
an application module importing torch, an extra top-level package
`src/legacy`. The baseline code fails the acyclic contract with exactly the
four cycle edges listed in `00_baseline.md`.

## 4. Complexity and maintainability

Cyclomatic complexity (`radon cc`), unchanged by construction (code moved,
not rewritten):

| Scope | Blocks | Average CC | A | B | C |
|-------|-------:|-----------:|--:|--:|--:|
| `src/` baseline | 294 | 2.49 | 274 | 18 | 2 |
| `src/` now | 294 | 2.49 | 274 | 18 | 2 |

`validate_predictions` went from 10 to 9: it no longer reads the
configuration when `max_horizon` is missing. Most complex functions:
`train_model` 13 (`infrastructure/torch/trainer.py:159`), `run_backtest` 12
(`application/backtest.py:62`), `plot_grouped_bars` 10, `plot_holiday_windows`
9, `plot_heatmaps` 9, `validate_predictions` 9, `FeaturePipeline.transform` 8,
`feature_changes` 8, `get_periods` 7, `_scored` 7.

Maintainability index (`radon mi`), mean over non-empty modules:

| Package | Modules | Mean MI | Lowest module |
|---------|--------:|--------:|---------------|
| domain | 12 | 65.3 | features.py 40.3 |
| application | 3 | 66.2 | backtest.py 56.8 |
| application.analysis | 4 | 66.9 | diagnostics.py 53.4 |
| infrastructure | 9 | 76.7 | lgbm.py 46.1 |
| infrastructure.torch | 9 | 75.8 | trainer.py 43.4 |
| infrastructure.plotting | 2 | 56.9 | figures.py 37.2 |
| interfaces | 1 | 64.8 | launch.py 64.8 |
| **src** | **40** | **70.0** | figures.py 37.2 |

Baseline: 66.6 over 33 modules. The rise comes from splitting mixed modules
(`features/build.py` 37.5 became `domain/features.py` 40.3 and a small feature
store; `eval/backtest.py` 44.1 became `domain/evaluation.py` and
`application/backtest.py` 56.8), not from rewriting code.

## 5. Tests and coverage

| | Baseline | Now |
|-|---------:|----:|
| Tests (full suite, `pytest -m ""`) | 293 | 311 |
| Coverage of `src/` | 86% (2,315 statements) | 86% (2,343 statements, 330 missed) |

The 18 new tests: 16 golden-master tests (ADR 0001), the architecture test
and the byte-for-byte check of the stored scalers. Coverage gaps are the
same as in the baseline: `infrastructure/plotting/figures.py` 0% (used only by
scripts), `infrastructure/lgbm.py` 46% (its tests run in a child process),
`application/training.py` 76%, `interfaces/launch.py` 71%.

## 6. Audit problems after this step

| ID | Status | Where now |
|----|--------|-----------|
| P1 hard-coded factory | open (patterns step) | `infrastructure/model_factory.py:29` |
| P2 dependency cycles | **fixed** | none left; enforced by the acyclic contract |
| P3 inverted dependencies | **fixed** | the project root lives in `infrastructure/paths.py`; the training loop's plotting import is inside infrastructure |
| P4 file I/O mixed with logic | reduced | the domain has none (contract). Still mixed: `application/backtest.py` (result CSVs, stored baseline scores), the adapters' training summaries (`infrastructure/lgbm.py:274`, `torch/neural.py:187`), `interfaces/launch.py` (result readers) |
| P5 monolithic training loop | open (Observer) | `infrastructure/torch/trainer.py:159`, optional `checkpoint_path`, `log_path`, `figure_path` |
| P6 business logic in scripts | open (use cases and CLI step) | `scripts/run_audit.py` (710 lines), `scripts/run_analysis.py` (717 lines) |

## 7. How to reproduce

```bash
source .venv/bin/activate
lint-imports --no-cache
pytest -q -m "" --cov=src --cov-report=term
radon raw -s src
radon cc -a -s src
radon mi -s src
```

The package and module graphs come from parsing the `from src... import`
statements of every module with Python's `ast` module, as in the baseline.
