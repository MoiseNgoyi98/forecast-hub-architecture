# ADR 0009: One fit skeleton for the learned models

- Status: accepted
- Date: 2026-11-27

## Context

`NeuralForecaster.fit` and `LightGBMForecaster.fit` repeated the same steps:
fit the feature pipeline on the rows up to the fit end (principle P3), compute
the longest lag of the features, place the training origins, train, and write
a one-row training summary as CSV into the results directory (P4 in both
adapters). The order of these steps is what keeps every scaler and every
training window inside the fitted period; repeating it in each adapter meant a
new model could get it wrong.

## Decision

`LearnedForecaster` (`src/domain/learned.py`) holds the skeleton:

```
fit(train_panel, config):
    pipeline = FeaturePipeline.fit(rows up to fit_end)
    origins = training_origins(first date, origin_settings(config), longest lag, fit_end)
    train(train_panel, origins, config)                 # hook
    summary_store(config).save_training_summary(name, training_summary())  # hooks
```

Hooks: `train` and `training_summary` (required), `summary_store` (where the
summary goes, a `ResultStore`), `origin_settings` (by default the
configuration itself; LightGBM widens the look-back for its window features).
`ResultStore` gains `save_training_summary`; `FileResultStore` writes the same
`metrics/{run}_training_summary.csv` as before. Both adapters derive from
`LearnedForecaster` and keep only their own training.

## Alternatives considered

- **A helper function called by both adapters**: shares the code but not the
  order; an adapter could still skip or reorder the steps.
- **Composition (a fit runner taking the model as an argument)**: equivalent,
  but the adapters already are `Forecaster` subclasses, and the steps need
  their attributes (pipeline, feature configuration).
- **Leave the duplication**: two copies of the rule that keeps the scalers
  inside the fitted period.

## Consequences

- Forecasts, weights, boosting rounds and training summaries are unchanged
  (training golden master, forecast golden master and the LightGBM refit,
  all exact).
- A new learned model implements three hooks and inherits the order of the
  steps; `tests/test_learned.py` checks the order, the fit end of the scalers,
  the placement of the origins and the stored summary with a minimal model.
- The adapters no longer write their summary file themselves; the training
  log, figure and checkpoint are written by the training observers (ADR 0008).
