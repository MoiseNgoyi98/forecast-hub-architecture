# Architecture of forecast-hub

The entry point to the architecture. It describes the system as it is: what
it does, how its code is layered and checked, which patterns it uses and why,
and how a training run, a forecast request and the test evaluation pass
through it. How it got there, step by step and measured, is in the documents
of section 8; why each structural choice was made is in the ADRs (section 7).

## 1. Purpose and scope

forecast-hub forecasts daily sales of 50 store-family series of the
Corporación Favorita data (10 stores, 5 families), 1 to 28 days ahead. It
builds a clean daily panel from the Kaggle files, trains and evaluates
seasonal-naive baselines, a GRU, a compact Transformer and LightGBM on rolling
origins, selects and freezes models on the validation period only, evaluates
the test period once, and serves the frozen models through a REST API.

What it never does:

- read the test period while the configuration's lock is closed
  (`allow_test: false`), outside the single, tagged test evaluation;
- train in the forecast service: served models are restored, never fitted;
- give a model an input dated after its forecast origin, or a column not known
  in advance for the forecast days;
- redistribute the Kaggle data: the data and the trained models are mounted
  into the container, never copied.

The forecasting study (protocol, data, results, decisions) is documented in
[`docs/forecasting/`](../forecasting/protocol.md); this document covers the
code that implements it.

## 2. C4 model

Diagram sources are in [`diagrams/`](diagrams/), next to their rendered
images (section 9).

### Level 1: system context

![System context](diagrams/c4_context.png)

### Level 2: containers

Two things run: the command line, one process per command (one per training
run, because PyTorch and LightGBM cannot share a process), and the forecast
service, in a container built locally. Everything else is files.

![Containers](diagrams/c4_containers.png)

### Level 3: components, one diagram per layer

**Domain**: the rules of the study and the models that need no framework;
the ports through which the other layers are reached.

![Domain components](diagrams/c4_domain.png)

**Application**: use cases that take data and ports and return results; the
forecast service.

![Application components](diagrams/c4_application.png)

**Infrastructure**: the adapters of the ports, the framework models, the
writers of documents and figures.

![Infrastructure components](diagrams/c4_infrastructure.png)

**Interfaces**: the entry points and the composition root, the one place that
builds adapters.

![Interfaces components](diagrams/c4_interfaces.png)

## 3. Dependency rule and contracts

![Layers](diagrams/layers.png)

`interfaces -> application | infrastructure -> domain`: application and
infrastructure never import each other; the use cases reach files, models and
processes through the ports of `src/domain/ports.py`, and only the composition
root (`src/interfaces/composition.py`) knows the adapters. Seven
`import-linter` contracts (`.importlinter`) check the rule on every test run
(`tests/test_architecture.py`); each contract was shown to fail on a probe
module that breaks it when it was added (recorded in `01_layers.md` to
`04_api.md`):

| Contract | Rule | What it prevents |
|----------|------|------------------|
| Hexagonal layers (exhaustive) | the four layers above; every package of `src/` belongs to one | use cases that write files themselves (audit problem P4); a new package outside the rule |
| Domain purity | no PyTorch, LightGBM, scikit-learn, Matplotlib, YAML, PyArrow, file, process or web-framework module in `src.domain` | rules that can only be tested with files or a framework |
| Application without frameworks | no PyTorch, LightGBM, Matplotlib, FastAPI, Starlette, Pydantic, Uvicorn in `src.application`, directly or indirectly | a use case that loads a model framework or draws, so that it cannot run on in-memory ports |
| No cycles | no dependency cycle between sibling packages, at any depth | the cycles of the starting code (P2) |
| Interfaces without direct frameworks | `src.interfaces` imports no ML or plotting framework itself | an entry point that loads PyTorch to list its options (`--list` loads neither PyTorch nor LightGBM) |
| Reporting without frameworks | generated documents and tables load no model or plotting framework | a document writer that depends on how figures or models are made |
| REST API through the composition root | `src.interfaces.api` imports no `src.infrastructure` module | an endpoint that builds its own adapters beside the service |

Two pragmatic choices: pandas and NumPy are allowed in the domain (ADR 0003),
and the analysis use case writes its figures through a port of its own
(`AnalysisOutputs`), because its 16 figures are its result (ADR 0013).

## 4. Patterns

Each pattern answers a problem found in the starting code or met during the
redesign; none was added for its own sake. Left out on purpose: a caching
decorator for features (no measured need; a cache keyed on input frames is a
leakage risk) and a dependency-injection framework (one composition root is
enough).

| Pattern | Problem it answers | Where | ADR |
|---------|--------------------|-------|-----|
| Strategy | interchangeable models in one harness | `Forecaster` and its implementations | 0004 |
| Adapter | PyTorch and LightGBM do not speak the port | `NeuralForecaster`, `LightGBMForecaster` | 0004 |
| Factory + Registry | a model chosen by if/else on its name (P1); baselines and commands listed by hand | `Registry`, `MODELS`, `BASELINE_FAMILIES`, `COMMANDS`, `RegistryModelFactory` | 0006, 0012 |
| Builder | the settings of a run assembled by hand in four places | `ExperimentBuilder` | 0007 |
| Template Method | two copies of the fit steps that keep scalers inside the fitted period | `LearnedForecaster.fit` and its hooks | 0009 |
| Observer | outputs passed as optional parameters of the training loop (P5) | `TrainingObserver` and five observers | 0008 |
| Decorator | nothing checked what a model received; served models must not be fitted | `LeakageGuard`, `PretrainedForecaster` | 0010, 0014 |
| Pipeline | twelve hard-coded cleaning calls in an implicit order | `PanelStep`, `PANEL_STEPS` | 0011 |
| Repository (ports) | use cases wrote files and the registry (P4) | eight ports in `src/domain/ports.py`, their adapters | 0005, 0013 |
| Command | business logic in 15 scripts (P6); no common entry point | `Command`, `COMMANDS`, `src/interfaces/cli.py` | 0012, 0017 |
| Facade | one entry point for forecasts, for the API and the command line | `ForecastService` | 0014, 0015 |

**Strategy and Adapter.** The harness knows only `fit` and `predict`; the
baselines implement them directly, the framework models wrap a PyTorch module
or a LightGBM booster.

![Strategy and Adapter](diagrams/class_strategy_adapter.png)

**Factory and Registry.** A builder registers under a name with a decorator;
the factory builds the model a configuration names. Adding a model is one new
class and one registration (`tests/test_open_closed.py`); a new module is
activated by one import line.

![Factory and Registry](diagrams/class_factory_registry.png)

**Builder.** One run's settings (group, base configuration, seed, frozen
settings, overrides, training length, name) in a fixed order of precedence.

![Builder](diagrams/class_builder.png)

**Template Method.** `LearnedForecaster.fit` fits the feature pipeline on the
fitting period, chooses the training origins, calls `train` and saves the
summary; the network and LightGBM supply the steps.

![Template Method](diagrams/class_template_method.png)

**Observer.** The training loop notifies; early stopping, the progress log,
the checkpoint, the history and the curve figure react.

![Observer](diagrams/class_observer.png)

**Decorator.** `LeakageGuard` checks every input of `fit` and `predict`
(columns by availability, dates against the origin) and fails loudly; the
harness puts it around every model, and the service around every served run.
`PretrainedForecaster` makes `fit` do nothing.

![Decorator](diagrams/class_decorator.png)

**Pipeline.** The panel is built by eight named steps in a fixed order, each a
function of the panel and the shared inputs.

![Pipeline](diagrams/class_pipeline.png)

**Repository (ports).** Results, registry, panel, configurations, stored
models, run launches and analysis outputs are ports; files, Parquet, YAML,
PyTorch weights and processes are adapters. Every use case runs on in-memory
ports in the tests (`tests/memory_ports.py`, `tests/serving_fakes.py`).

![Repository](diagrams/class_repository.png)

**Command.** Each action is a class with a name, its options and `run`; the
command line has one sub-command per registered command and logs each run.
Training runs are launched as commands in their own process.

![Command](diagrams/class_command.png)

**Facade.** `ForecastService` restores the final models once, guards them,
reads the panel with the lock closed, and answers forecast requests; the REST
API and the `forecast` command only call it.

![Facade](diagrams/class_facade.png)

## 5. Sequences

**A training run and its backtest.** The `train` command wires the ports; the
use case builds the experiment, the factory builds the model, and the harness
fits, guards, forecasts every origin, scores and registers the run.

![Backtest sequence](diagrams/seq_backtest.png)

**A forecast request.** The 50 series of one origin are forecast together and
cached, so that a served forecast equals the harness's forecast bit for bit.

![API request sequence](diagrams/seq_api_request.png)

**The test evaluation.** Refused without `--unlock-test`, with uncommitted
source changes, when the tag `pre-test-freeze` is not at HEAD, or when test
results already exist; each planned run is then refitted and scored in its
own process, with the lock opened in memory only.

![Test evaluation sequence](diagrams/seq_test_evaluation.png)

## 6. Data rules

| Rule | Where it holds |
|------|----------------|
| Periods: train 2013-01-01 to 2016-03-31, validation 2016-04-01 to 2016-12-31, test 2017-01-01 to 2017-08-15 (modelled data start on 2013-01-02) | `configs/base.yaml`, `src/domain/periods.py` |
| Test lock: while `allow_test` is false, the panel is read without the rows after the validation end, and scoring the test period raises | `load_panel` (`src/infrastructure/panel_store.py`), `slice_period` (`src/domain/periods.py`) |
| Single test evaluation: unlocked flag, clean sources, tag at HEAD, no earlier results; lock opened in memory only | `authorize_test_access`, `run_test_evaluation` (`src/application/refit.py`) |
| Availability of every column: target, known in advance, past only, static, flag | `src/domain/schema.py`; derived features in `src/domain/features.py` |
| Inputs at an origin: past rows dated up to the origin, without flags; forecast days with known-in-advance and static columns only | `cut_inputs` (`src/domain/evaluation.py`) |
| Checked at run time for every model | `LeakageGuard` (`src/domain/leakage.py`) |
| Scalers, encoders, subset and feature selection fitted on train dates (train and validation for the final refit only) | `LearnedForecaster.fit`, `src/application/subset.py` |
| Serving: final models only, never fitted; panel read with the lock forced closed; after 2016-12-31 only the known-in-advance and static columns are read from disk; origins 2014-03-11 to 2016-12-31 | `ForecastService`, `PanelSource.known_future` |
| `test.csv` and `sample_submission.csv` are never read | `src/infrastructure/raw_data.py` refuses them |

Each rule has its tests: the leakage and perturbation tests, the lock tests,
the guard tests, and for serving a copy of the panel with other 2017 sales
that gives the same forecasts.

## 7. Architecture decision records

| ADR | Decision |
|-----|----------|
| [0001](adr/0001-golden-master.md) | Golden master before any refactoring: forecasts, scores, training runs and the panel compared exactly |
| [0002](adr/0002-layers-and-intermediate-rule.md) | Four layers, no cycles, and an intermediate dependency rule |
| [0003](adr/0003-pandas-and-numpy-in-the-domain.md) | pandas and NumPy allowed in the domain |
| [0004](adr/0004-strategy-and-adapter.md) | Strategy and Adapter for the models (kept from the starting code) |
| [0005](adr/0005-repository-ports.md) | Repository ports for results and the run registry |
| [0006](adr/0006-factory-and-registry.md) | Factory and Registry for models and baselines |
| [0007](adr/0007-experiment-builder.md) | Experiment builder; the hexagonal rule in force |
| [0008](adr/0008-training-observers.md) | Observers of the training loop |
| [0009](adr/0009-learned-forecaster-template.md) | One fit skeleton for the learned models |
| [0010](adr/0010-leakage-guard.md) | A leakage guard around every forecaster in the harness |
| [0011](adr/0011-panel-pipeline.md) | The panel built by a pipeline of cleaning steps |
| [0012](adr/0012-command-line-interface.md) | Command pattern and one command-line interface |
| [0013](adr/0013-use-cases-and-presentation.md) | Use cases take data and return data; presentation is infrastructure |
| [0014](adr/0014-forecast-service-facade.md) | Facade for forecasts, and the data rules of serving |
| [0015](adr/0015-rest-api.md) | REST API with FastAPI over the forecast service |
| [0016](adr/0016-container.md) | Container with mounted data and models, CPU only |
| [0017](adr/0017-one-entry-point.md) | One entry point, the command line; documentation in two sets |

Smaller decisions, one row each: [`decision_log.md`](decision_log.md).

## 8. Map of the documentation

| Where | What it is for |
|-------|----------------|
| `README.md` | installation, commands, API, tests |
| `docs/architecture/architecture.md` | this document: the architecture as it is |
| [`00_baseline.md`](00_baseline.md) | the starting code, measured (dependencies, cycles, complexity, coverage, audit problems P1 to P6) |
| [`01_layers.md`](01_layers.md) | four layers, cycles removed, first contracts |
| [`02_patterns.md`](02_patterns.md) | the patterns, the hexagonal rule |
| [`03_use_cases.md`](03_use_cases.md) | the scripts' logic moved into use cases and commands |
| [`04_api.md`](04_api.md) | forecast service, REST API, container, latency |
| [`quality_scenarios.md`](quality_scenarios.md) | the six quality attributes as scenarios, measured on the final code |
| [`before_after.md`](before_after.md) | the code at the start and after each step, in one table |
| `step2_plan.md` to `step6_plan.md` | the plan of each step, as approved before it started |
| [`adr/`](adr/), [`decision_log.md`](decision_log.md) | decisions (section 7) |
| [`diagrams/`](diagrams/) | Mermaid sources and rendered images of this document |
| [`docs/forecasting/`](../forecasting/protocol.md) | the forecasting study: [protocol](../forecasting/protocol.md), [data card](../forecasting/data_card.md), [audit](../forecasting/audit_report.md), [ablation](../forecasting/ablation_notes.md), [test results](../forecasting/test_results.md), [analysis](../forecasting/analysis_notes.md), [compute budget](../forecasting/compute_budget.md), [environment](../forecasting/environment.md), [decision log](../forecasting/decisions.md) (frozen) |
| [`tests/golden/README.md`](../../tests/golden/README.md) | what the golden masters and golden outputs record and how they are compared |

The measurement documents (00 to 04), the step plans, the ADRs and the
decision logs are records of their date: they name the code as it was, for
example the programs of `scripts/` that the commands replaced:

| Former program (until the documentation step) | Command (`python -m src.interfaces.cli ...`) |
|-----------------------------------------------|----------------------------------------------|
| `run_audit.py` | `audit` |
| `select_subset.py` | `select-subset` |
| `build_panel.py` | `build-panel` |
| `build_features.py` | `build-features` |
| `run_baseline.py` | `baseline` |
| `train.py` | `train` |
| `run_grid.py` | `grid` |
| `run_seeds.py` | `seeds` |
| `compare_models.py` | `compare` |
| `run_ablation.py` | `ablation --runs-only` |
| `analyze_ablation.py` | `ablation --summary-only` |
| `evaluate_test.py` | `evaluate-test` |
| `summarize_test.py` | `summarize-test` |
| `run_analysis.py` | `analysis` |
| `report_env.py` | `report-env` |

The same holds for module paths: the step documents before the layers step
name modules such as `src/models/` or `src/eval/`, whose code is now in the
four layers.

## 9. Diagrams

Every diagram is a Mermaid source (`.mmd`) with its rendered image (`.png`)
next to it, in `diagrams/` and in `docs/forecasting/figures/`. Rendered with
Mermaid CLI 12.2.0 on a white background, at scale 2:

```bash
for source in docs/architecture/diagrams/*.mmd; do
  npx -y @mermaid-js/mermaid-cli@12.2.0 -s 2 -b white -i "$source" -o "${source%.mmd}.png"
done
```

The figures of the forecasting study keep the scale they were first drawn
at: `pipeline` 2, `pipeline_horizontal` 3, `pipeline_slide` 4 (a 16:9 slide);
the three were rendered again with this version when their labels changed to
the commands. `architecture` (the network) and `protocol_timeline` are as
first rendered.

`tests/test_references.py` checks that every source has its image.
