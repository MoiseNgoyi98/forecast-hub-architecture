# ADR 0010: A leakage guard around every forecaster in the harness

- Status: accepted
- Date: 2026-11-27

## Context

Leakage was prevented by construction only: the harness cuts the inputs of
each origin (`cut_inputs`, from the availability of every column in the
schema, principle P2) and the models receive nothing else. Tests checked the
cut and the feature code with perturbations, but nothing checked at run time
what a model actually received. A change of the schema (a new column with the
wrong availability), of `cut_inputs`, or of a script that calls a model
directly would let a future value reach a model and silently improve its
score.

## Decision

`LeakageGuard(model, horizon)` (`src/domain/leakage.py`) is a decorator with
the `Forecaster` interface. Before passing the call on, it checks:

- `fit`: the rows hold only the fit columns (no flag except the closed-day
  mask the loss needs);
- `predict`: `past` holds only the non-flag columns and no date after the
  origin; `future_known` holds only known-in-advance and static columns, dated
  from origin + 1 day to origin + horizon.

A violation raises `LeakageError`; forecasts pass through unchanged.
`run_backtest` wraps every model it scores, so the guard cannot be forgotten
by a caller.

## Alternatives considered

- **Apply the guard only in the composition root**: callers that build their
  own model (tests, future entry points) would bypass it.
- **Assertions inside `cut_inputs`**: they would check the cut against itself;
  the guard checks what the model receives, whoever produced it.
- **Check values, not only dates and columns** (e.g. compare with a
  perturbed panel): stronger, but it needs the full panel at every origin;
  the perturbation tests of the feature code already do that offline.

## Consequences

- Every backtest, including the golden master and the LightGBM refit, runs
  through the guard with identical forecasts and scores.
- Cost: dates and column names only; the full validation backtest of a
  network takes the same time within noise (10.7 s vs 10.7-11.3 s), a
  baseline about 0.1-0.2 s more over 248 origins.
- `tests/test_leakage_guard.py` shows that each kind of leak (a past row after
  the origin, a flag in `past` or in the fit rows, a target or past-only column
  in `future_known`, a date beyond the horizon) is rejected.
