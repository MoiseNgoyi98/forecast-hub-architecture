# ADR 0006: Factory and Registry for models and baselines

- Status: accepted
- Date: 2026-11-27

## Context

Models were chosen by name in an if/else (audit problem P1): `make_forecaster`
returned the LightGBM forecaster when the configured name was `lgbm` and the
neural forecaster for every other name, so a new model meant editing that
function, and an unknown name surfaced only deep inside the neural adapter.
Baselines were built by a function that listed the seasonal-naive and
seasonal-mean classes by hand. The training and refit use cases imported
`make_forecaster` from infrastructure (2 of the remaining application ->
infrastructure dependencies).

One constraint shapes the design: PyTorch and LightGBM load two OpenMP
runtimes that crash together, so building one model family must never import
the other.

## Decision

- A generic `Registry[T]` in the domain (`src/domain/registry.py`):
  `register(*names)` decorator, `create(name, ...)`, `names()`; a duplicate
  name or an unknown name raises `ValueError` listing the known names.
- Models: the registry `MODELS` in `src/infrastructure/model_factory.py`, with
  one builder per family (`lgbm`; `gru` and `transformer`). Each builder
  imports its framework inside the function, so registering them imports
  neither framework (checked by
  `tests/test_registry.py::test_registering_the_models_loads_no_framework`).
- Port `ModelFactory.create(model_config, group, run_name, feature_config,
  validation_panel)` in the domain; adapter `RegistryModelFactory(results_dir)`
  looks the configured name up in `MODELS`. The results directory belongs to
  the adapter (the composition root builds it per run), so the use cases no
  longer pass a path, and the domain port needs no `pathlib`.
- Baselines: the registry `BASELINE_FAMILIES` in `src/domain/baselines.py`;
  each family returns its configured instances (`seasonal_naive` from
  `baselines.seasons`, `seasonal_mean` from `baselines.mean_weeks`), and
  `baseline_model(name, config)` looks the name up among them.
- `train_and_evaluate` and `refit_and_evaluate` receive a `ModelFactory`
  (`models`) and lose their `results_dir` parameter; the composition root adds
  `model_factory(results_dir)`.

## Alternatives considered

- **Self-registering adapters** (a decorator on `NeuralForecaster` and
  `LightGBMForecaster`): registration would run when the adapter module is
  imported, which imports its framework; listing the models would then load
  both OpenMP runtimes.
- **A dict from name to class**: the two families take different
  constructor arguments, so the dict would still need code per family; the
  registered builders are that code, one function each.
- **Keep the if/else**: two families today, but every new model edits the
  same function (P1), and the use cases keep importing infrastructure.

## Consequences

- A new model family is one registered builder; nothing that creates models
  changes. `tests/test_registry.py` checks that every file of configs/models/
  has a registered model.
- An unknown model or baseline name fails at creation with the list of known
  names.
- Application -> infrastructure dependencies: 4 -> 2 (the model configuration
  readers, removed by the experiment builder).
- The network builders inside the neural adapter (`MODEL_BUILDERS`, GRU or
  Transformer from the same configuration section) stay a name -> function
  table; it is already free of conditionals and private to the adapter.
