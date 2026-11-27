# Patterns: the architecture after the design-pattern step

Measured on 2026-11-27 with the same tools as `00_baseline.md` and
`01_layers.md`. Forecasts, scores, training runs and the panel build are those
of the golden masters (ADR 0001, `tests/golden/README.md`): every sub-step
kept them exact. Plan: `step3_plan.md`; decisions: ADR 0004 to 0011 and
`decision_log.md`.

## 1. Summary

| | Baseline | Layers (01) | Patterns (now) |
|-|---------:|------------:|---------------:|
| Dependency cycles between packages | 5 | 0 | 0 |
| Application -> infrastructure dependencies | n/a | 11 | **0** |
| Import-linter contracts | 0 | 4 | 5 |
| Modules in `src/` (non-empty) | 33 | 40 | 51 |
| Lines / SLOC in `src/` | 6,133 / 4,282 | 6,248 / 4,332 | 7,325 / 4,917 |
| Functions and classes (radon blocks) | 294 | 294 | 433 |
| Average cyclomatic complexity | 2.49 | 2.49 | **2.11** |
| Blocks of rank C | 2 | 2 | **1** |
| Mean maintainability index | 66.6 | 70.0 | **73.3** |
| Tests (full suite) | 293 | 311 | 352 |
| Coverage of `src/` | 86% | 86% | **88%** |

The 139 new blocks are small: ports, adapters, observers, steps and their
methods. They lower the average complexity; the one function of rank C left is
`train_model` (12, the epoch loop and the learning-rate schedule).

## 2. Dependencies

### Between layers

| From \ To | domain | infrastructure | application |
|-----------|-------:|---------------:|------------:|
| application | 20 | **0** | |
| infrastructure | 34 | | **0** |
| interfaces | 1 | 8 | 0 |

Import statements per pair of layers. Application and infrastructure do not
know each other: the use cases see only the domain (rules and ports), the
adapters implement the domain's ports, and only the composition root
(`src/interfaces/composition.py`) builds the adapters and hands them to the use
cases.

```mermaid
flowchart TB
    subgraph interfaces
        composition["composition root"]
        launch
    end
    subgraph application
        backtest
        training
        refit
        experiments
        analysis["analysis/*"]
    end
    subgraph infrastructure
        stores["FileResultStore, CsvRunRegistry,<br/>ParquetPanelSource, YamlConfigSource"]
        factory["RegistryModelFactory"]
        torch["torch/* (NeuralForecaster, TorchModelStore,<br/>observers)"]
        lgbm["LightGBMForecaster"]
        plotting["plotting/*"]
    end
    subgraph domain
        ports["ports: ResultStore, RunRegistry, PanelSource,<br/>ConfigSource, ModelFactory, ModelStore"]
        rules["Forecaster, LearnedForecaster, LeakageGuard,<br/>Registry, Experiment, evaluation, features,<br/>metrics, cleaning (PanelStep), baselines"]
    end
    composition --> stores & factory & torch
    application --> ports & rules
    stores & factory & torch & lgbm -.implement.-> ports
    torch & lgbm --> rules
    factory -.lazy.-> torch & lgbm
    torch --> plotting
```

### Contracts (`.importlinter`, run by `tests/test_architecture.py`)

| Contract | Rule |
|----------|------|
| Hexagonal layers | `interfaces > application \| infrastructure > domain`, exhaustive over `src`; application and infrastructure independent |
| Domain purity | no torch, lightgbm, sklearn, matplotlib, yaml, pyarrow, pathlib, os, io, csv, shutil, glob, subprocess in `src.domain`, directly or indirectly |
| Application frameworks | no torch, lightgbm, matplotlib in `src.application`, directly or indirectly |
| Interfaces frameworks | no direct import of torch, lightgbm, matplotlib in `src.interfaces` |
| Acyclic siblings | no cycle between sibling packages or modules, at any depth |

Every contract was checked to fail on a probe module (an application module
importing infrastructure and the reverse, a domain or application module
importing torch, an extra top-level package). No cycle exists between modules;
drawing the direct modules of `infrastructure` as one box and `torch` as
another shows two arrows between the boxes (the factory imports the neural
adapter lazily; the neural adapter imports the result and feature stores),
but between the modules themselves the path goes one way.

## 3. The patterns

| Pattern | Problem it answers | Participants | ADR | Checked by |
|---------|--------------------|--------------|-----|------------|
| Strategy | interchangeable models in one harness | `Forecaster`; naive, mean, LightGBM, neural | 0004 | golden master |
| Adapter | PyTorch and LightGBM differ from the port | `NeuralForecaster`, `LightGBMForecaster` | 0004 | golden master, LightGBM refit |
| Repository | use cases wrote files and the registry (P4); 7 of the 11 dependencies | ports `ResultStore`, `RunRegistry`, `PanelSource`, `ConfigSource`, `ModelStore`; file adapters | 0005 | in-memory fakes, `test_model_store.py` |
| Factory + Registry | model chosen by if/else (P1); baselines listed by hand | `Registry`, `ModelFactory`, `RegistryModelFactory`, `MODELS`, `BASELINE_FAMILIES` | 0006 | `test_registry.py` |
| Builder | run settings assembled by hand in four places | `ExperimentBuilder`, `Experiment` | 0007 | `test_experiments.py` |
| Observer | outputs as optional parameters of the training loop (P5) | `TrainingObserver`, `EarlyStopping`, `ProgressLog`, `CheckpointWriter`, `HistoryLog`, `CurveFigure` | 0008 | training golden master, event-order test |
| Template Method | two copies of the fit steps that keep scalers inside the fitted period | `LearnedForecaster.fit` and its hooks | 0009 | `test_learned.py`, golden masters |
| Decorator | nothing checked at run time what a model receives | `LeakageGuard` around every model in `run_backtest` | 0010 | `test_leakage_guard.py` |
| Pipeline | 12 hard-coded cleaning calls, implicit order | `PanelStep`, `PanelInputs`, `PANEL_STEPS` | 0011 | panel golden masters (synthetic, real) |

Left out on purpose: a caching decorator for features (no measured need, and
a cache keyed on input frames is a leakage risk) and a dependency-injection
framework (one composition root is enough).

### Class diagrams

**Strategy, Adapter, Template Method and Decorator** (the model side):

```mermaid
classDiagram
    class Forecaster {
        <<abstract>>
        name
        fit(train_panel, config)
        predict(past, future_known, origin, config)
        run_info()
    }
    class LearnedForecaster {
        <<abstract>>
        fit(train_panel, config)
        origin_settings(config)
        train(train_panel, origins, config)*
        training_summary()*
        summary_store(config)*
    }
    class SeasonalNaive
    class SeasonalMean
    class NeuralForecaster
    class LightGBMForecaster
    class LeakageGuard {
        model: Forecaster
        horizon
    }
    class PretrainedForecaster {
        trained: Forecaster
    }
    Forecaster <|-- SeasonalNaive
    Forecaster <|-- SeasonalMean
    Forecaster <|-- LearnedForecaster
    LearnedForecaster <|-- NeuralForecaster
    LearnedForecaster <|-- LightGBMForecaster
    Forecaster <|-- LeakageGuard
    Forecaster <|-- PretrainedForecaster
    LeakageGuard o-- Forecaster
    PretrainedForecaster o-- Forecaster
```

**Repository, Factory + Registry and Builder** (what the use cases depend on):

```mermaid
classDiagram
    class ResultStore {
        <<port>>
        save_backtest(result, model, period)
        metrics(model, period, suffix)
        replace_metrics(table, model, period, suffix)
        save_training_summary(run, summary)
    }
    class RunRegistry {
        <<port>>
        append(row)
        require_committed_sources()
        tags_at_head()
    }
    class PanelSource {
        <<port>>
        load(config)
    }
    class ConfigSource {
        <<port>>
        model_config(model)
        frozen_overrides(model)
        final_config(model)
    }
    class ModelFactory {
        <<port>>
        create(model_config, group, run_name, feature_config, validation_panel)
    }
    class ModelStore {
        <<port>>
        run_names()
        load(run_name)
    }
    class Registry~T~ {
        register(names)
        create(name)
        names()
    }
    class ExperimentBuilder {
        group(group)
        base(config)
        seed(seed)
        frozen()
        overrides(overrides)
        training_length(epochs)
        named(run_name)
        model_settings()
        build() Experiment
    }
    ResultStore <|.. FileResultStore
    RunRegistry <|.. CsvRunRegistry
    PanelSource <|.. ParquetPanelSource
    ConfigSource <|.. YamlConfigSource
    ModelFactory <|.. RegistryModelFactory
    ModelStore <|.. TorchModelStore
    RegistryModelFactory --> Registry~T~ : MODELS
    ExperimentBuilder --> ConfigSource
```

**Observer** (the training loop):

```mermaid
classDiagram
    class TrainingObserver {
        on_train_begin(n_parameters, device)
        on_epoch_end(report, model)
        on_train_end(model, result)
    }
    class EarlyStopping {
        best_epoch
        best_value
        should_stop()
        restore_best(model)
    }
    TrainingObserver <|-- EarlyStopping
    TrainingObserver <|-- ProgressLog
    TrainingObserver <|-- CheckpointWriter
    TrainingObserver <|-- HistoryLog
    TrainingObserver <|-- CurveFigure
    class train_model {
        <<function>>
        observers
        stopping: EarlyStopping
    }
    train_model --> TrainingObserver : notifies
```

**Pipeline** (the panel build):

```mermaid
classDiagram
    class PanelStep {
        name
        apply(panel, inputs) panel
    }
    class PanelInputs {
        raw
        stores
        families
        settings
        closure_min_days
    }
    class build_panel {
        <<function>>
        steps = PANEL_STEPS
    }
    build_panel --> PanelStep : runs in order
    PanelStep ..> PanelInputs
```

### A backtest through the ports

```mermaid
sequenceDiagram
    participant S as script (scripts/train.py)
    participant C as composition root
    participant T as train_and_evaluate
    participant B as ExperimentBuilder
    participant F as ModelFactory
    participant H as run_backtest
    participant G as LeakageGuard
    participant M as model (LearnedForecaster)
    participant R as ResultStore
    participant Y as RunRegistry
    S->>C: result_store, run_registry, model_factory, config_source
    S->>T: model, group, config, panel, ports
    T->>B: group, base, seed, overrides, named
    B-->>T: Experiment
    T->>F: create(model settings, group, run name)
    F-->>T: model (framework imported here)
    T->>H: model, panel, period, config, results, registry
    H->>G: wrap model
    H->>G: fit(rows up to the fit end)
    G->>M: fit: pipeline, origins, train, summary
    M->>R: save_training_summary
    loop every origin
        H->>G: predict(past, future_known, origin)
        G->>G: check columns and dates
        G->>M: predict
    end
    H->>R: metrics of the baselines (gains)
    H->>R: save_backtest
    H->>Y: append(run)
    H-->>T: BacktestResult
```

## 4. Complexity and maintainability

Ten most complex functions of `src/`: `train_model` 12 (C), `plot_grouped_bars`
10, `run_backtest` 10 (was 12), `plot_holiday_windows` 9, `plot_heatmaps` 9,
`validate_predictions` 9, `FeaturePipeline.transform` 8, `feature_changes` 8,
`get_periods` 7, `_scored` 7.

| Package | Modules | Mean MI | Lowest module |
|---------|--------:|--------:|---------------|
| domain | 17 | 72.0 | features.py 40.3 |
| application | 4 | 72.8 | backtest.py 64.1 |
| application.analysis | 4 | 66.9 | diagnostics.py 53.3 |
| infrastructure | 10 | 75.5 | lgbm.py 46.0 |
| infrastructure.torch | 12 | 78.5 | trainer.py 45.5 |
| infrastructure.plotting | 2 | 56.9 | figures.py 37.2 |
| interfaces | 2 | 72.7 | launch.py 64.8 |
| **src** | **51** | **73.3** | figures.py 37.2 |

## 5. Tests and coverage

352 tests in the full suite (349 in the default run, 3 marked slow), 41 more
than after the layering step: the training and panel-build golden masters, and
one test module per pattern (`test_registry.py`, `test_experiments.py`,
`test_model_store.py`, `test_learned.py`, `test_leakage_guard.py`, the
in-memory ports in `test_backtest.py`, the observer and pipeline tests).

Coverage of `src/`: 88% (2,750 statements, 342 missed). Gaps:
`infrastructure/plotting/figures.py` 0% (used by scripts only),
`interfaces/composition.py` 0% (used by scripts only; the tests build the
adapters directly), `infrastructure/lgbm.py` 50% (its tests run in a child
process), `interfaces/launch.py` 71%, `application/training.py` 79%.

## 6. Audit problems

| ID | Status | Where it stands |
|----|--------|-----------------|
| P1 hard-coded factory | **fixed** | `Registry` and `ModelFactory` (ADR 0006) |
| P2 dependency cycles | fixed (layers step) | acyclic contract |
| P3 inverted dependencies | fixed (layers step) | hexagonal contract |
| P4 file I/O mixed with logic | **fixed in domain and application** | ports for results, registry, panel, configuration, models; the analysis keeps one existence check of the test summary before opening the test lock (ADR 0005); the scripts still read and write files (next step) |
| P5 monolithic training loop | **fixed** | observers (ADR 0008) |
| P6 business logic in scripts | open | `scripts/run_audit.py` (710 lines), `scripts/run_analysis.py` (717 lines): the use-case and command-line step |

## 7. How to reproduce

```bash
source .venv/bin/activate
lint-imports --no-cache
pytest -q -m "" --cov=src --cov-report=term
radon raw -s src
radon cc -a -s src
radon mi -s src
```

The Mermaid sources above are rendered to images in the documentation step.
