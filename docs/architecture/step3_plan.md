# Design patterns: plan

Goal: introduce the design patterns of the target architecture, each one
answering a problem measured in `00_baseline.md` or `01_layers.md`, until the
hexagonal rule holds (`interfaces > application | infrastructure > domain`:
use cases never import infrastructure). Forecasts and scores stay exactly
those of the golden master; every pattern gets an ADR.

Done means:

- the 11 application -> infrastructure dependencies of `01_layers.md` are 0,
  and the layers contract is the hexagonal one, with no exception;
- P1 (factory by if/else), P4 (file I/O in domain and use cases) and P5
  (side effects of the training loop as optional parameters) are fixed;
- the golden master and a new training golden master pass after every
  sub-step.

Not in this step: command-line interface (Command, step S4), REST API and
container (Facade, step S5), the logic of the scripts (P6, step S4).

## 1. Patterns and the problems they answer

| Pattern | Problem (evidence) | Participants | Layer | ADR |
|---------|--------------------|--------------|-------|-----|
| Strategy (present) | interchangeable models in one harness | `Forecaster` port (`domain/forecaster.py`); SeasonalNaive, SeasonalMean, LightGBMForecaster, NeuralForecaster | domain / infrastructure | 0004 (documents the existing patterns) |
| Adapter (present) | PyTorch and LightGBM APIs differ from the port | `NeuralForecaster`, `LightGBMForecaster` | infrastructure | 0004 |
| Repository | use cases write and read files and the registry directly (P4): `application/backtest.py:48, 201, 219-221` (CSV), `:167` (`append_run`), `analysis/diagnostics.py:47` (`load_panel`), `refit.py` (`load_config`, git state); 7 of the 11 application -> infrastructure dependencies | ports in `domain/ports.py`: `ResultStore`, `RunRegistry`, `PanelSource`, `ConfigSource`, `ModelStore`; file adapters in infrastructure | ports: domain; adapters: infrastructure | 0005 |
| Factory + Registry | model chosen by if/else on its name (P1, `infrastructure/model_factory.py:29`); baselines by a dict (`application/refit.py:baseline_model`); adding a model edits these functions; 2 dependencies | `Registry` (generic, `domain/registry.py`) with a `register(*names)` decorator; `ModelFactory` port; builders registered in infrastructure, each importing its framework lazily (one OpenMP runtime per process) | domain / infrastructure | 0006 |
| Builder | the run configuration (model settings + overrides or frozen settings + seed + refit epochs) is assembled by hand in `application/training.py:train_and_evaluate`, `application/refit.py:refit_model_config` and `tests/golden_master.py:lightgbm_forecaster`, and `scripts/run_seeds.py` applies overrides itself; 2 dependencies on `model_configs` | `ExperimentBuilder` (application) producing an immutable `Experiment` (domain): model settings, frozen overrides, refit epochs, feature group, seed, period, run name | application / domain | 0007 |
| Observer | `train_model` (CC 13, `infrastructure/torch/trainer.py:159`) takes `checkpoint_path`, `log_path`, `figure_path`, `figure_dpi`, `label` and decides early stopping inline (P5) | `TrainingObserver` (`on_epoch_end`, `on_train_end`); `EarlyStopping`, `CheckpointWriter`, `HistoryLog`, `CurveFigure`, `ProgressLog` | infrastructure (torch) | 0008 |
| Template Method | `NeuralForecaster.fit` and `LightGBMForecaster.fit` repeat the same skeleton: fit the feature pipeline up to `fit_end`, compute the longest lag and the training origins, train, record a training summary as CSV (`torch/neural.py:187`, `lgbm.py:274`) | `LearnedForecaster.fit` skeleton with hooks `training_origins`, `train`, `summary`; the summary goes to the `ResultStore` | domain (skeleton) / infrastructure (hooks) | 0009 |
| Decorator | leakage is prevented by the harness only (`cut_inputs`); nothing checks at run time what a model actually receives | `LeakageGuard(Forecaster)`: checks that `past` ends at the origin and that `future_known` holds only known-in-advance and static columns, dated origin+1 ... origin+horizon; applied by `run_backtest` | domain | 0010 |
| Pipeline / Chain of Responsibility | `build_panel` (`domain/cleaning.py:263`) hard-codes a sequence of 12 cleaning calls; a new source (e.g. weather) means editing it | `PanelStep` (one step, `apply(panel) -> panel`), ordered list built from the panel configuration | domain | 0011 |

Considered and left out:

- **Caching decorator for features** (`CachedFeatures` in the catalogue): the
  features are rebuilt per origin by design (the harness gives each origin its
  own frames); no measurement shows a need, and a cache keyed on frames would
  be a new source of leakage risk. Revisit only if the performance scenario
  of the quality model requires it.
- **A DI framework or a global service locator**: dependencies are passed
  explicitly (constructor or function arguments) and assembled in one
  composition root, `src/interfaces/composition.py`.

## 2. Safety net before touching training

The golden master restores trained networks; it never trains one. Observer
and Template Method change the training path of the networks, so sub-step
3.0 adds a **training golden master** first:

- `NeuralForecaster.fit` on the synthetic panel of the tests (CPU, seed
  fixed, 2 epochs, tiny GRU and Transformer), recording the training history,
  a SHA-256 of the final weights and the forecasts at 3 origins; compared
  exactly (seeded CPU training is bit-reproducible, `docs/environment.md`);
- `build_panel` on the synthetic raw frames of `tests/test_clean.py`, recorded
  as a fixture and compared exactly (the real `train.csv` is not in the
  project, so the real panel cannot be rebuilt).

## 3. Sub-steps

One commit each; after each: ruff, `lint-imports`, the full suite
(`pytest -m ""`), both golden masters.

| # | Content | Application -> infrastructure after it | ADR |
|---|---------|---------------------------------------:|-----|
| 3.0 | Training golden master and panel-build golden master (tests only). | 11 | |
| 3.1 | Ports `ResultStore`, `RunRegistry` in `domain/ports.py`; adapters `FileResultStore`, `CsvRunRegistry` (wrapping `run_registry.py`, including the code-version checks used by the refit); `run_backtest`, `fill_best_naive_gain`, `train_and_evaluate` and the refit use cases receive them; composition root `interfaces/composition.py`; scripts and tests updated (tests can pass in-memory fakes). | 7 (done: 6, see the decision log) | 0005 |
| 3.2 | Ports `PanelSource`, `ConfigSource`; adapters over `panel_store.py` and `config.py`; diagnostics and refit receive them. | 4 | 0005 |
| 3.3 | `Registry` + `ModelFactory` port; models and baselines registered by name; `make_forecaster` and `baseline_model` become registry look-ups. | 2 | 0006 |
| 3.4 | `ExperimentBuilder` and `Experiment`; training, refit, golden master and scripts build their runs through it. **Contract switched to the hexagonal rule**; the frameworks contract checks indirect imports again (application can no longer reach a framework). | 0 | 0007 |
| 3.5 | Port `ModelStore` and `FileModelStore`: saving and loading a trained network (weights, scalers, configuration) in one place; `tests/golden_neural.py` restores networks through it instead of rebuilding them by hand. | 0 | 0005 (amended) |
| 3.6 | Observer: `train_model(model, data, settings, seed, observers)`; early stopping, checkpoint, history, figure and progress log as observers. | 0 | 0008 |
| 3.7 | Template Method: `LearnedForecaster.fit` skeleton; both adapters implement the hooks; training summaries go to the `ResultStore`. | 0 | 0009 |
| 3.8 | Decorator: `LeakageGuard`, applied by `run_backtest`; a perturbation test shows it rejects a leaking input. | 0 | 0010 |
| 3.9 | Pipeline: `PanelStep` chain for `build_panel`. | 0 | 0011 |
| 3.10 | `02_patterns.md`: measurements as in `01_layers.md`, UML class diagram per pattern and one sequence diagram (a backtest run through the ports), ADR 0004 (existing Strategy and Adapter). | 0 | 0004 |

The order follows the dependencies: the ports (3.1, 3.2) give the factory
and the builder somewhere to read configurations from; the contract flips as
soon as the count reaches 0 (3.4); the training changes (3.6, 3.7) come after
the training golden master (3.0) and after the `ResultStore` they write to.

## 4. Contracts at the end of the step

```ini
[importlinter:contract:layers]
name = Hexagonal: interfaces > application | infrastructure > domain
type = layers
containers =
    src
layers =
    interfaces
    application | infrastructure
    domain
exhaustive = true
```

`application | infrastructure` makes the two layers independent: neither
may import the other. Checked on the current code, this contract reports
exactly the 11 dependencies listed in `01_layers.md`. Only `interfaces`
(the composition root and, later, the CLI and the API) knows both. The
other three contracts stay; the frameworks contract drops
`allow_indirect_imports`, since application then reaches no framework at
all.

## 5. Call sites and compatibility

Use cases gain explicit parameters (the ports and the factory) instead of
reaching for files and modules. Recommendation, as for the restructuring:
update the call sites directly (15 scripts, the tests), no defaults that
import infrastructure (they would break the hexagonal contract), no
re-exports. Scripts get their dependencies from
`interfaces/composition.py` in one line; tests pass in-memory fakes or the
file adapters with a temporary directory.

## 6. Risks and what this step does not change

| Risk | Mitigation |
|------|------------|
| Early stopping as an observer changes which epoch is kept, or when weights are copied. | Training golden master (3.0) compares history and final weights bit for bit; the observer keeps the same comparison (`val_wape < best - min_delta`) and the same copy point. |
| The registry imports a framework eagerly and loads both OpenMP runtimes in one process. | Builders are registered as functions that import their framework when called; `test_running_lightgbm_does_not_import_pytorch` and `test_lightgbm_test_run_never_loads_pytorch` stay. |
| Ports grow into a second copy of the file layout. | Ports name what the use case needs (store a backtest, read a baseline's scores, append a run), not file paths; paths stay inside the adapters. |
| The leakage guard rejects valid inputs or slows the backtest. | It checks only dates and column names already fixed by `cut_inputs`; the golden master and the full backtest of the score check run through it; runtime measured before and after. |
| Pattern for its own sake. | Every row of section 1 names the measured problem; caching was left out for lack of one. |

Not changed: forecasts, metrics, features, splits, hyperparameters and
configuration values; the golden fixtures; the scripts' command-line
options; `docs/decisions.md`, `results/`, `models/`, `data/`.
