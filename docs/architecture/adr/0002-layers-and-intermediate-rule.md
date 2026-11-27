# ADR 0002: Four layers, no cycles, and an intermediate dependency rule

- Status: accepted
- Date: 2026-11-27

## Context

The starting code (`00_baseline.md`) had seven packages (`analysis`, `data`,
`eval`, `features`, `models`, `train`, `utils`) organised by technical topic,
with five dependency cycles (C1 to C5) and inverted dependencies (the
project root defined in the CSV loader; the training loop importing the
plotting style of the analysis package). Nothing checked the dependencies, so
any change could add a new cycle. Forecasting rules, file access and framework
code were mixed in the same modules (`features/build.py`, `eval/backtest.py`,
`eval/metrics.py` reading the base configuration).

The target architecture is ports and adapters: `interfaces -> application ->
domain <- infrastructure`, where use cases never import infrastructure. Getting
there needs ports and patterns (Repository, Factory + Registry, Observer) that
change how objects are created and wired, which the golden master can only
protect one pattern at a time.

## Decision

1. Four layers under `src/`: `domain` (forecasting rules), `application`
   (use cases and analyses), `infrastructure` (files, configuration, run
   registry, model frameworks, plots), `interfaces` (entry points). Modules
   were moved into them in eight sub-steps (`step2_plan.md`, `01_layers.md`),
   by moving files and whole functions only; the golden master and the full
   suite passed after each sub-step.
2. Intermediate dependency rule for this stage: the classic layered order
   `interfaces > application > infrastructure > domain`, each layer importing
   only the layers below it. It is acyclic and enforced now; the 11
   application -> infrastructure module dependencies it still allows are
   listed in `01_layers.md` as the work of the patterns step, after which the
   contract becomes the hexagonal rule (application never imports
   infrastructure).
3. Four import-linter contracts in `.importlinter`, run by the test suite:
   exhaustive layers; a domain with no framework and no file or process
   module, directly or indirectly; no direct framework import in application
   and interfaces; no cycle between sibling packages at any depth. Each
   contract was checked to fail on a probe module.
4. Imports were updated directly in `src/`, `scripts/` and `tests/` (about 190
   statements); no compatibility re-export was left in the old packages.

## Alternatives considered

- **Hexagonal rule from the start, with temporary exceptions.** The 11
  application -> infrastructure imports would have to be listed as
  `ignore_imports`; the contract would hold, but say little until the
  patterns step, and the list would change at every pattern.
- **Keep the topic packages and only cut the cycle edges.** Removes C1 to C5
  but leaves rules, files and frameworks mixed, so no purity contract is
  possible.
- **Compatibility re-exports in the old packages.** Would keep the old
  packages (and their cycles) in the import graph, block the exhaustive
  layers contract, and give two import paths per symbol, which breaks
  `monkeypatch.setattr` on module attributes.
- **Indirect checking for the framework contract.** Under the intermediate
  rule every use case reaches a framework through the model factory, so the
  contract would always fail; it checks direct imports, and the
  one-framework-per-process rule is checked at run time by
  `tests/test_lgbm.py` and `tests/test_refit.py`.

## Consequences

- No dependency cycle at any level; a new one fails the test suite.
- The domain (12 modules, 1,658 SLOC) is testable without PyTorch, LightGBM,
  Matplotlib or file access.
- Module paths changed: scripts and tests import from the new modules; the
  data card text written by `scripts/build_panel.py` (and checked verbatim)
  still names `src/data/schema.py` and changes in the documentation step;
  `docs/decisions.md` keeps the historical module names.
- The intermediate rule still lets use cases depend on infrastructure
  (P1 factory, P4 result files, run registry, panel store); the patterns step
  removes these 11 dependencies and switches the layers contract to the
  hexagonal rule.
- Complexity, coverage and every forecast are unchanged (`01_layers.md`).
