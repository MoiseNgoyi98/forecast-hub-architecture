# ADR 0005: Repository ports for results and the run registry

- Status: accepted (results and run registry); extended by the panel and
  configuration sources and the model store in later sub-steps
- Date: 2026-11-27

## Context

The backtest use case wrote and read files itself (audit problem P4): it
wrote five CSV files per run, read the stored scores of the baselines to
compute the gains, rewrote the baselines' score tables, and appended to the
run registry, choosing every path from `PROJECT_ROOT` and the configuration.
The training and refit use cases did the same for their reference and
registry paths, and the refit called the git checks of the registry module
directly. Four of the 11 application -> infrastructure dependencies left by
ADR 0002 came from this. Testing a use case meant writing to a temporary
directory and reading CSV files back.

## Decision

Two ports in `src/domain/ports.py`, named after what the use cases ask for:

- `ResultStore`: `save_backtest(result, model, period)`,
  `metrics(model, period, suffix)` (a stored score table; fails if the model
  was not scored), `replace_metrics(table, model, period, suffix)`;
- `RunRegistry`: `append(row)`, `require_committed_sources()`,
  `tags_at_head()` (the registry records the commit of every run, so it also
  answers whether the code is exactly a commit).

Adapters in infrastructure: `FileResultStore(root)` (the CSV layout and
formats moved unchanged from the use case: `date_format="%Y-%m-%d"` for the
backtest files, plain `to_csv` when a score table is replaced) and
`CsvRunRegistry(path, repo_root)` over the existing registry functions.

The use cases receive the ports as arguments: `run_backtest(..., results,
registry, baseline, references)`, `fill_best_naive_gain(period, config,
results)`, `train_and_evaluate(..., results, references, registry, ...)`,
`evaluate_baseline(..., results, registry)`,
`refit_and_evaluate(..., results, registry, results_dir)`,
`authorize_test_access(unlock, freeze_tag, registry)`. The composition root
`src/interfaces/composition.py` builds the file adapters from the
configuration (`result_store`, `run_registry`); scripts take them from there,
tests use the file adapters in a temporary directory or in-memory fakes.

## Alternatives considered

- **Keep path parameters with defaults** (the previous design): the use cases
  would still depend on `PROJECT_ROOT` and the CSV layout, and the hexagonal
  contract could never hold.
- **One generic repository with `read(key)` / `write(key, frame)`**: it would
  only rename file paths; the use cases would still decide the layout.
- **A separate port for the git checks** (source control): the checks exist
  only to make a registered run traceable to a commit, so they stay with the
  registry; a second port would add wiring without a second implementation.

## Consequences

- The backtest, training and refit use cases no longer import
  `infrastructure.paths` or `infrastructure.run_registry`; 6 application ->
  infrastructure dependencies remain (from 11).
- A backtest can run on in-memory ports
  (`tests/test_backtest.py::test_backtest_runs_on_in_memory_ports`).
- Stored files are byte-for-byte those of before: the CSV calls moved
  unchanged, the golden master scores are compared on the same tables.
- The models still receive a `results_dir` for their own training files (log,
  summary, figure, checkpoint); the model store and the training observers
  move those behind ports in later sub-steps.

## Extension: panel and configuration sources

Two more ports, for the same reason (use cases reading files and modules of
infrastructure directly):

- `PanelSource.load(config)`: the panel, with the test lock of the
  configuration. Adapter `ParquetPanelSource` over `load_panel`, the single
  reader of the panel file. The model analysis
  (`load_analysis_panel`) receives it instead of importing the panel store;
  it still refuses to open the lock before the test summary exists (a guard
  on a path given by the caller, not a data read).
- `ConfigSource.final_config(model)`: the frozen settings of a model.
  Adapter `YamlConfigSource` over configs/final/. The refit plan
  (`evaluation_plan`, `frozen_refit_epochs`) receives it instead of calling
  `load_config`. The port grows with the experiment builder (model settings,
  frozen overrides).

The composition root adds `panel_source()` and `config_source()`.
Application -> infrastructure dependencies: 6 -> 4 (the model factory and
the model configuration readers, removed by the factory registry and the
experiment builder).

## Extension: model store

`ModelStore` (`run_names()`, `load(run_name)`) gives the use cases trained
models ready to forecast. Adapter `TorchModelStore(root, device)` in
`src/infrastructure/torch/model_store.py` restores a network from the three
files of a run, whose layout is defined once in
`src/infrastructure/torch/run_files.py` (the neural adapter writes them
through it). `PretrainedForecaster` (domain) wraps a restored model so that
the harness scores it without refitting. The composition root's
`model_store(config)` imports PyTorch only when it is called, since LightGBM
runs use the same composition root.

The restore code was a test helper (`tests/golden_neural.py`) and is now the
store; the golden master restores the saved networks through it, with the
same forecasts (exact). The weights of the training loop's checkpoint are
still written by the loop itself; the checkpoint observer takes that over.
