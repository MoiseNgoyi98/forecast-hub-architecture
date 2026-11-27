# ADR 0008: Observers of the training loop

- Status: accepted
- Date: 2026-11-27

## Context

`train_model` (`src/infrastructure/torch/trainer.py`, complexity 13) trained
the networks and also decided everything a run leaves behind (audit problem
P5): optional parameters `checkpoint_path`, `log_path`, `figure_path`,
`figure_dpi` and `label` switched on the checkpoint, the CSV history and the
loss figure, and early stopping and the restoration of the best weights were
written inline in the loop. A new output (for example a run-registry entry
per epoch) meant another optional parameter, and the loop imported
Matplotlib.

## Decision

- The loop tells observers what happens: `TrainingObserver` with
  `on_train_begin(n_parameters, device)`, `on_epoch_end(report, model)` and
  `on_train_end(model, result)`; every hook does nothing by default.
  `EpochReport` carries epoch, training loss, validation WAPE, learning rate
  and seconds.
- `EarlyStopping` is the observer that keeps the best weights and asks the
  loop to stop after `patience` epochs without improvement (validation WAPE
  below the best one minus `min_delta`); without validation every epoch counts
  as the best, so the final refit runs all epochs and keeps the last weights.
  `train_model` builds it from the settings unless one is given, and restores
  its weights after the last epoch.
- The outputs are observers in `src/infrastructure/torch/observers.py`:
  `ProgressLog`, `CheckpointWriter`, `HistoryLog`, `CurveFigure` (the plotting
  function moved there unchanged). The neural adapter passes them in that
  order, which is the order of the old code.
- `train_model(model, train_set, settings, seed, evaluate, observers,
  stopping)`; the five optional output parameters are gone.

## Alternatives considered

- **Early stopping inside the loop, observers for outputs only**: simpler
  wiring, but the stopping rule stays fixed in the loop; as an observer it can
  be replaced (another patience rule, a time budget) without touching the
  loop.
- **Callbacks as plain functions**: three hooks per output become three
  functions to pass; a class groups the state each output needs (path,
  label).
- **Keep the optional parameters**: every new output is a new parameter (P5).

## Consequences

- The training golden master (four CPU trainings: history, SHA-256 of the
  weights and of the checkpoint, files written, forecasts) is unchanged, and
  so are the forecast golden master and every score.
- `trainer.py` no longer imports Matplotlib or the plotting style; the
  complexity of `train_model` goes from 13 to 12 (the scheduler and the
  epoch loop remain).
- A new output is a new observer; `tests/test_trainer.py` records the order
  of the events with a test observer.
