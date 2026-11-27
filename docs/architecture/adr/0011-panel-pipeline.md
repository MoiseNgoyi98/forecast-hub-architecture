# ADR 0011: The panel is built by a pipeline of cleaning steps

- Status: accepted
- Date: 2026-11-27

## Context

`build_panel` (`src/domain/cleaning.py`) built the daily grid and then made a
fixed sequence of 12 calls (closures, promotion flag, calendar, store
attributes, holiday aggregation and join, daily oil and join, transactions,
schema). Every cleaning function was already small and tested on toy frames,
but adding a source (for example weather, which the data card lists as
optional) meant editing `build_panel` itself, and the order of the steps,
which matters (closures before the calendar features that read them; the
schema last), was implicit in the code.

## Decision

- `PanelStep(name, apply)`: one step, `apply(panel, inputs) -> panel`.
  `PanelInputs` gives every step the raw files, the stores and families of the
  subset, the panel settings and the closure threshold.
- `PANEL_STEPS`: the eight steps in order (`closed_flags`, `promo_recorded`,
  `calendar`, `static`, `holidays`, `oil`, `transactions`, `schema`), each
  calling the existing cleaning functions with the same arguments as before.
- `build_panel(raw, stores, families, panel_config, closure_min_days,
  steps=PANEL_STEPS)` builds the daily grid and runs the steps.
- The order is defined in code. The plan had it read from the panel
  configuration; adding a `steps` key to configs/base.yaml would change the
  base configuration and its hash, which is recorded with every stored score,
  so the default order stays in code and `steps` is an argument.

## Alternatives considered

- **Chain of Responsibility proper** (each step decides whether to pass on):
  every step always runs here, so a plain pipeline is enough.
- **Step order in configs/base.yaml**: configurable without code, but it
  changes a configuration that the stored results refer to (see above).
- **Keep the sequence of calls**: works, but a new source edits the function
  and the order stays implicit.

## Consequences

- The panel built from the real raw files equals `data/processed/panel.parquet`
  exactly, and the synthetic panel equals its fixture
  (`tests/test_golden_training.py`).
- A new source is one step placed before `schema`
  (`tests/test_clean.py::test_a_new_step_extends_the_panel_without_changing_the_others`).
- `build_panel` is now complexity 2.
