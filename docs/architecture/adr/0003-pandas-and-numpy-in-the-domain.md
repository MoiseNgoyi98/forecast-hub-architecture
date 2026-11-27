# ADR 0003: pandas and numpy are allowed in the domain

- Status: accepted
- Date: 2026-11-27

## Context

A domain layer is usually kept free of every third-party library, so that the
business rules depend on nothing that can change under them. In this project
the forecasting rules are expressed on tables and arrays: the panel is a
pandas DataFrame of 50 daily series, the feature pipeline produces numpy
blocks (`SeriesArrays`), the harness cuts DataFrames at each origin, and the
metrics reduce arrays. The `Forecaster` port receives and returns DataFrames.

Rewriting these rules on plain Python objects would mean converting the panel
at every boundary and re-implementing grouping, joins and vectorised
arithmetic. Every forecast and score would then come from new code, which the
golden master would have to prove equal to the old one, value by value.

## Decision

The domain may import pandas, numpy and the standard library, and nothing
else. The contract `domain-pure` in `.importlinter` forbids, directly or
indirectly: torch, lightgbm, sklearn, matplotlib, yaml, pyarrow, and the
file and process modules pathlib, os, io, csv, shutil, glob and subprocess.
`json` is allowed because `config_hash` serialises a dictionary to hash it,
without touching a file.

pandas and numpy are treated as the vocabulary of the domain (like the
standard library), not as frameworks: the domain never reads or writes a file
through them (`read_csv`, `to_parquet` and the like appear only in
infrastructure and application), and it never depends on a model library.

## Alternatives considered

- **A domain of plain Python objects** (dataclasses for series, lists for
  forecasts). Pure in the strict sense, but every rule would be rewritten and
  every boundary would convert data; the cost and the risk to behaviour
  preservation are high, and the gain is small for a single-team project
  whose data is tabular by nature.
- **Allow every library the rules happen to use** (no purity contract). The
  domain would slowly absorb YAML parsing, file access and plotting again, as
  in the original `features/build.py` and `eval/metrics.py`.
- **Allow pyarrow as well.** It is only needed to read and write Parquet
  files, which is storage; keeping it forbidden keeps file formats out of
  the domain.

## Consequences

- The domain modules are moved code, not rewritten code; their forecasts and
  scores are those of the golden master.
- Domain tests need only pandas and numpy (no PyTorch or LightGBM).
- A pandas or numpy upgrade can change floating-point results of the domain;
  such an upgrade is a deliberate change that rebuilds the golden fixtures
  (ADR 0001).
- File reading with pandas cannot be forbidden by an import contract (the
  functions belong to pandas itself); it is kept out of the domain by review
  and is visible in the module table of `01_layers.md`.
