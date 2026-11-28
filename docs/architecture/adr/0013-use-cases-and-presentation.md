# ADR 0013: Use cases take data and return data; presentation is infrastructure

- Status: accepted
- Date: 2026-11-28

## Context

The data scripts held the logic of their action next to its presentation
(audit problem P6): `run_audit.py` (710 lines) computed every audit number,
drew five figures with Matplotlib, wrote JSON and CSV files and built the
Markdown report in one module; `select_subset.py`, `build_panel.py` and
`build_features.py` did the same at a smaller scale. None of the logic could be
called without reading the raw files from their fixed paths and writing every
output.

## Decision

- **Use case**: one function in `src/application/` per action. It receives
  the data it works on (raw frames, the panel, the configuration) and the ports
  it needs, and returns a result object; it reads no file, writes nothing and
  draws nothing. `audit_data(raw, config) -> AuditReport`,
  `select_subset(train, stores, config) -> SubsetChoice`,
  `build_clean_panel(raw, subset, config) -> PanelBuild`,
  `fit_feature_scalers(panel, config, feature_config) -> FeatureBuild`.
- **Presentation is an adapter**: figures go to `src/infrastructure/plotting/`
  (`audit.py`, `panel.py`); generated documents and data files go to a new
  `src/infrastructure/reporting/` (`audit_report.py`, `subset.py`,
  `data_card.py`, `markdown.py`). A writer takes plain values or a domain
  result type: infrastructure never imports application, so a result type a
  writer needs lives in the domain (`AuditReport`, next to the audit
  functions); the other result types stay in their use case and the writers
  receive their fields.
- **Storing the panel** is part of the `PanelSource` port (`save`), next to
  `load` and its test lock.
- **Command**: loads the inputs, calls the use case, hands the result to the
  writers, prints the console summary (ADR 0012). Output paths and file
  contents are unchanged (golden outputs, `tests/test_golden_outputs.py`).
- A contract keeps the reporting adapters free of model and plotting
  frameworks (`.importlinter`, contract `reporting`).

## Alternatives considered

- **Use cases that write their outputs through a "report" port**: one port
  per document with one implementation each; the gain (swapping the Markdown
  writer) is not needed, and the use case would still decide the file layout.
- **Keep the figures and the report in the use case module**: the application
  contract forbids Matplotlib there, and every test of a number would draw
  figures.
- **Result types all in the domain**: the domain would gain types that only
  one use case and its command use.

## Consequences

- The audit numbers, the subset choice, the panel counts and the scaler fit
  can be computed and tested on frames in memory.
- The generated texts (report, data card, subset header) still name the
  scripts that produce them; they are kept byte for byte by the golden
  outputs and change with the documentation.
- The training-window check of `build-features` uses the PyTorch dataset; it
  stays in the command, which imports it only when it runs.

## Exception: the model analysis

The model analysis writes 19 tables and 16 figures, and each figure plots
frames built half-way through its analysis (pivots, episode totals,
residual series). Returning every such frame would move the figure logic
into the command and change the drawing code that the pixel golden checks.
Its use case (`src/application/analysis/model_analysis.py`) therefore
writes through one port, `AnalysisOutputs` (`save_table` and one method per
kind of figure), implemented by `FileAnalysisOutputs`
(`src/infrastructure/analysis_outputs.py`), which calls the plotting
functions with the paths and resolution. The use case still names no file
and imports no plotting library, and its tests can record the outputs in
memory.

