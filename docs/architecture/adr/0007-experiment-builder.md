# ADR 0007: Experiment builder, and the hexagonal rule in force

- Status: accepted
- Date: 2026-11-27

## Context

The settings of a run were assembled by hand wherever a run started:
`train_and_evaluate` applied the tuning overrides to the model's
configuration and copied the base configuration with the run's seed;
`refit_model_config` merged the frozen selection with a fixed training
length, choosing the setting with a table kept in the refit module; the
golden master rebuilt the frozen LightGBM settings itself; the seed script
applied overrides again before freezing a configuration. Each place read the
configuration files through infrastructure functions, which left the last 2
application -> infrastructure dependencies of ADR 0002.

## Decision

- `Experiment` (domain, `src/domain/experiment.py`): run name, model, feature
  group, model settings, configuration with the run's seed. The domain also
  holds the rules the builder applies: `run_name_for` and
  `training_length_setting` (boosting rounds for LightGBM, epochs for the
  networks).
- `ExperimentBuilder` (application, `src/application/experiments.py`), built
  for one model from a `ConfigSource`, with steps `group`, `base`, `seed`,
  `frozen`, `overrides`, `training_length`, `named`; `model_settings()`
  returns the settings alone, `build()` the experiment. Overrides are applied
  once, in a fixed order: frozen selection, explicit overrides, training
  length, which reproduces the dictionaries the code built before
  (`tests/test_experiments.py` compares them for the three models).
- `ConfigSource` gains `model_config(model)` and `frozen_overrides(model)`.
- Training, refit, the golden master and `scripts/run_seeds.py` build their
  runs through it; `train_and_evaluate` and `refit_and_evaluate` receive a
  `ConfigSource` (`configs`).
- With no application -> infrastructure import left, the layers contract
  becomes the hexagonal rule `interfaces > application | infrastructure >
  domain` (application and infrastructure independent), and the framework
  contract checks application indirectly; interfaces keep a direct-import
  check, since the composition root reaches the frameworks through the
  adapters.

## Alternatives considered

- **Keyword arguments on the use cases** (`frozen=True, epochs=...`): the
  combination rules would stay spread over the use cases and the scripts.
- **A configuration class per model**: typed, but every model setting would be
  declared twice (YAML and code), and the configs are the reference of every
  stored result.
- **Keep the order of overrides implicit**: the frozen selection and the tuning
  overrides touch the same keys; a fixed, documented order is what makes the
  result reproducible.

## Consequences

- Application -> infrastructure dependencies: 0 (from 11 at the start of the
  step); a new one fails the hexagonal contract (both directions were checked
  with probe modules).
- Model settings are built in one place; the refit test forces the CPU with a
  `ConfigSource` subclass instead of patching a module attribute.
- `refit_model_config(model, epochs, configs)` stays as a short form of the
  builder for the test script's pre-check.
