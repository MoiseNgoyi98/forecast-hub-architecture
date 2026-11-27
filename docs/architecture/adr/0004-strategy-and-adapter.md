# ADR 0004: Strategy and Adapter for the models (kept from the starting code)

- Status: accepted
- Date: 2026-11-27

## Context

The starting code already scored every model through one harness: the
abstract class `Forecaster` (`fit`, `predict`) was implemented by the
seasonal baselines, the LightGBM model and the neural networks, and the
harness cut the inputs and joined the actuals itself (`00_baseline.md`,
section 6). The networks (GRU, Transformer in PyTorch) and LightGBM have
APIs of their own (tensors and modules; datasets and boosters), which the
harness never sees.

This ADR records these two patterns as decisions of the architecture, since
every later pattern builds on them.

## Decision

- **Strategy**: `Forecaster` (`src/domain/forecaster.py`) is the port of
  every model; the harness (`run_backtest`, `src/domain/evaluation.py`)
  depends on it only. Implementations: `SeasonalNaive`, `SeasonalMean`
  (`src/domain/baselines.py`), `LightGBMForecaster`
  (`src/infrastructure/lgbm.py`), `NeuralForecaster`
  (`src/infrastructure/torch/neural.py`). A model receives `past` (dates up to
  the origin) and `future_known` (known-in-advance columns) and returns one
  forecast per series and step (`FORECAST_COLUMNS`).
- **Adapter**: `NeuralForecaster` and `LightGBMForecaster` translate the port
  into their framework: features built from the frames the harness gives,
  tensors or feature tables, inverse scaling of the outputs. The domain never
  imports a framework (domain purity contract).
- Later patterns extend the port without changing it: a shared fit skeleton
  for the learned models (ADR 0009), the leakage guard and the pretrained
  wrapper as decorators (ADR 0010, 0005), the factory that builds models by
  name (ADR 0006).

## Alternatives considered

- **One model class with a `kind` switch**: every model change touches every
  other model's code.
- **The harness calling the frameworks directly**: it would import PyTorch and
  LightGBM together (two OpenMP runtimes that crash in one process) and could
  no longer cut the inputs in one place.

## Consequences

- New models implement two methods and are scored like every other model,
  with the same leakage guard and the same metrics.
- The golden master compares the forecasts of all three model families
  through the same port.
- The port fixes the input frames, so a model that needs another input (for
  example a weather forecast) needs a schema column with the right
  availability, not a new argument.
