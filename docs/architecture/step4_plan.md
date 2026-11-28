# Use cases and command-line interface: plan

Goal: the scripts stop holding business logic (audit problem P6). Every action
of the project becomes an application use case that takes data and ports and
returns results, plus one Command of a single command-line interface
(`python -m src.interfaces.cli <command>`). The scripts and
`scripts/reproduce.sh` call that interface. Every output file of the moved
logic is proved unchanged by golden outputs recorded with the current code;
no test period is evaluated again.

Starting point: 15 Python scripts, 3,684 lines (`00_baseline.md`), of which
`run_audit.py` (710) and `run_analysis.py` (720) hold most of the logic; the
hexagonal contracts of `02_patterns.md` hold.

## 1. From scripts to use cases

Rule for every script: computations move to an application use case (data in,
data out, storage through the ports of `src/domain/ports.py`); figures move to
`src/infrastructure/plotting/`, Markdown and file writers to a new
`src/infrastructure/reporting/`; argument parsing and wiring go to one Command
in `src/interfaces/commands/`. What stays in `scripts/` is a wrapper of three
lines that calls the command (section 5).

| Script (lines) | Use case(s) in `src/application/` | Moves to infrastructure | Stays in the command |
|----------------|-----------------------------------|-------------------------|----------------------|
| `run_audit.py` (710) | `audit.py`: `audit_data(raw, config) -> AuditReport` (the computations of `run_audit`, `month_ranges`) | `plotting/audit.py` (5 figures), `reporting/audit_report.py` (`write_report`, `markdown_table`, JSON writer `to_json_safe`) | load raw files, write report, tables, figures |
| `select_subset.py` (158) | `subset.py`: `select_subset(raw, config) -> SubsetChoice` (selection + `structural_check`) | `reporting/subset.py` (subset YAML and check JSON) | write `configs/subset.yaml` |
| `build_panel.py` (316) | `panel.py`: `build_clean_panel(raw, subset, config) -> PanelBuild` (panel + `summarise`) | `reporting/data_card.py` (`write_data_card`, provenance text), `plotting/panel.py` (example series), `PanelSource` gains `save` | write panel, card, figure |
| `build_features.py` (82) | `features.py`: `fit_feature_scalers(panel, config, feature_config) -> FeaturePipeline` (+ window check) | uses `feature_store` | save scalers |
| `run_baseline.py` (142) | `baselines.py`: `evaluate_baselines(panel, config, results, registry) -> by_h` (order of the reference baseline, best-naive gain, seasonal mean) | `plotting/baselines.py` | figure |
| `train.py` (141) | `train_and_evaluate` (exists) | none | options, official-run check, summary print |
| `run_grid.py` (139) | `tuning.py`: `run_grid(tuning, runs: RunLauncher, results) -> GridResult` (`grid_run_name`, `grid_table`, selection) | `process_launcher.py`: `SubprocessLauncher` (from `interfaces/launch.py`) implementing a new port `RunLauncher` | write `grid_val.csv`, `selected.yaml` |
| `run_seeds.py` (168) | `tuning.py`: `run_seeds(...) -> SeedResult` (`seed_row`, frozen settings of `freeze_config`) | `ConfigSource` gains `save_final` | write `seeds_val.csv`, `main_model.yaml`, `configs/final/` |
| `run_ablation.py` (71), `analyze_ablation.py` (302) | `analysis/ablation.py` (exists) + `run_ablation(...)`, `summarize_ablation(...)` (`summary_table`, `slices_table`, decision) | `plotting/ablation.py` (2 figures) | write tables, decision YAML |
| `compare_models.py` (178) | `comparison.py`: `compare_models(results, runs) -> Comparison` (`comparison_table`, `family_table`) | `plotting/comparison.py` | write tables, figure |
| `evaluate_test.py` (167) | `refit.py` (exists) + `evaluate_test_plan(...)` (plan, rebuild check of every refit configuration, resume rule) | `SubprocessLauncher` (one process per run) | unlock flag, freeze tag, `--only`, `--resume` |
| `summarize_test.py` (230) | `analysis/holdout.py` (exists) + `summarize_test(results, registry) -> TestSummary` (`validation_tables`, `runtime_table`, `runs_by_label`) | `plotting/holdout.py` | write tables, figure |
| `run_analysis.py` (720) | `analysis/model_analysis.py`: one function per analysis (`overall_table`, `representative_series`, `slice_comparisons`, `holiday_analysis`, `promotion_analysis`, `failure_analysis`, `residual_analysis`, `seasonal_naive_check`, `horizon_profile`) returning tables; `analyse_models(...)` running them | `plotting/figures.py` (exists, gains the fan and representative figures), forecast readers in `result_store` | paths, settings, printing |
| `report_env.py` (198) | `environment.py`: `compute_budget(runs) -> tables`, `environment_summary(env, runs)` | `reporting/environment.py` (the two Markdown documents) | write `docs/environment.md`, `docs/compute_budget.md` |

New ports (domain): `RunLauncher.launch(run)` (one process per training run),
`PanelSource.save`, `ConfigSource.save_final`, readers of stored forecasts on
`ResultStore`. Each use case receives what it reads as arguments or ports,
never a path.

## 2. One command-line interface (Command pattern)

```
python -m src.interfaces.cli <command> [options]
python -m src.interfaces.cli --list
```

- `Command` (`src/interfaces/commands/base.py`): `name`, `help`,
  `add_arguments(parser)`, `run(args) -> int`. One class per action,
  registered in a `Registry` of commands (ADR 0006); the CLI builds one
  argparse sub-command per registered command, runs it, logs its name,
  arguments and duration.
- Commands import their use cases and adapters inside `run`, so `--help`
  and `--list` load no framework, and a training command loads only its own
  (one OpenMP runtime per process).

| Command | Replaces | Options (same as today) |
|---------|----------|-------------------------|
| `audit` | `run_audit.py` | none |
| `select-subset` | `select_subset.py` | none |
| `build-panel` | `build_panel.py` | none |
| `build-features` | `build_features.py` | none |
| `baseline` | `run_baseline.py` | `--official` |
| `train` | `train.py` | `--model`, `--group`, `--set`, `--run-name`, `--results-dir`, `--official`, `--seed` |
| `grid` | `run_grid.py` | `--models`, `--resume` |
| `seeds` | `run_seeds.py` | `--resume` |
| `ablation` | `run_ablation.py` + `analyze_ablation.py` | `--models`, `--resume`, `--summary-only` |
| `compare` | `compare_models.py` | `--runs` |
| `evaluate-test` | `evaluate_test.py` | `--unlock-test`, `--resume`, `--only` |
| `summarize-test` | `summarize_test.py` | none |
| `analysis` | `run_analysis.py` | none |
| `report-env` | `report_env.py` | none |

`evaluate-test` keeps every safeguard of today: it refuses without
`--unlock-test`, without a clean source tree, and unless the freeze tag of
`configs/test.yaml` points at HEAD (`authorize_test_access`); it refuses to
start when test results already exist unless `--resume`; it rebuilds every
refit configuration before the first run; it runs each planned run in its own
process. No test in this step runs it with the lock open on the real data.

`scripts/reproduce.sh` keeps its steps and options; each step calls the CLI:

| Step | Today | After |
|------|-------|-------|
| data | `check_raw_data` | same |
| audit | `python scripts/run_audit.py` | `python -m src.interfaces.cli audit` |
| subset | `select_subset.py` | `cli select-subset` |
| panel | `build_panel.py` | `cli build-panel` |
| features | `build_features.py` | `cli build-features` |
| baselines | `run_baseline.py --official` | `cli baseline --official` |
| grid | `run_grid.py --resume` | `cli grid --resume` |
| seeds | `run_seeds.py --resume` | `cli seeds --resume` |
| compare | `compare_models.py` | `cli compare` |
| ablation | `run_ablation.py --resume`; `analyze_ablation.py` | `cli ablation --resume` |
| test | `evaluate_test.py --unlock-test`; `summarize_test.py` (only with `--unlock-test`) | `cli evaluate-test --unlock-test`; `cli summarize-test` (same guard) |
| analysis | `run_analysis.py` | `cli analysis` |
| env | `report_env.py` | `cli report-env` |

The process launcher starts `python -m src.interfaces.cli train ...` instead
of `python scripts/train.py ...`, with the same arguments.

## 3. Safety net: golden outputs

Sub-step 4.0 records, with the current scripts and before any move, what each
moved piece of logic produces; after every later sub-step the same inputs must
give the same files. Comparison: CSV, JSON, YAML and Markdown byte for byte;
figures by their decoded pixel arrays (the stored PNG files had their text
chunks removed, so file bytes are not comparable). Outputs go to a temporary
directory; nothing in `results/`, `configs/`, `docs/` or `models/` is written
by the tests.

### 3.1 Reproduction of files already in the repository

For the actions whose inputs are stored, the current code is first run into a
temporary directory and compared with the files in the repository. Where it
reproduces them, those files are the golden master; where it does not (a file
written by an older commit), the current output is recorded as the fixture and
the difference is reported before any move.

| Action | Inputs | Compared with |
|--------|--------|---------------|
| audit | `data/raw/` (train, stores, oil, holidays, transactions) | `results/audit/*`, `docs/audit_report.md`, audit figures |
| select-subset | `data/raw/` | `configs/subset.yaml`, `results/audit/subset_structural_check.json` |
| build-panel | `data/raw/` | `data/processed/panel.parquet` (exists), `docs/data_card.md`, example figure |
| build-features | panel up to the train end | `models/scalers/*.json` |
| baseline | panel up to the validation end | `results/metrics/naive_*_val*.csv` (exists), figure |
| grid, seeds (summaries) | stored validation metrics; every run exists, so `--resume` trains nothing | `results/tuning/grid_val.csv`, `selected.yaml`, `results/metrics/seeds_val.csv`, `main_model.yaml`, `configs/final/*.yaml` |
| ablation (summary) | stored ablation metrics | `results/ablation/ablation_val.csv`, `ablation_decision.yaml` |
| compare | stored validation metrics | `results/metrics/compare_val*.csv`, figure |
| summarize-test (tables) | stored test metrics and registry (no panel, no model) | `results/test/test_summary.csv`, `val_vs_test.csv`, `test_runtime.csv` |
| report-env | `results/runs/runs.csv` | `docs/compute_budget.md`; `docs/environment.md` without its commit and environment lines (they describe the machine and the commit of the run) |

The audit, the subset selection and the panel build read every date of the raw
files, by design, as the original runs did and as the panel rebuild of the
golden master already does; they fit and score nothing.

### 3.2 Model analysis on validation data only

The analysis reads stored forecasts (`results/test/predictions/`, validation
seed and ablation predictions), which are not in the project, so it cannot be
re-run as it is, and producing new test forecasts would be a new test
evaluation. Its golden master is therefore built on validation data only:

- forecasts of every label and seed the analysis expects, built on validation
  origins from the seasonal-naive forecast with a fixed per-label scaling (no
  model is trained or restored; the analysis code only needs forecast tables);
- an analysis configuration whose "test" window is the real validation period
  and whose "val" window lies in the train period;
- the panel read with the test lock closed (nothing after the validation end).

The current analysis functions (loaded from `scripts/run_analysis.py`) run on
these inputs; every table and the pixels of every figure are recorded. The
same inputs through the new use cases must give the same outputs. The ablation
slices and the test-summary figure, which also read missing prediction files,
are checked the same way on these inputs.

### 3.3 What already protects the rest

Forecast golden master, training golden master, the two panel golden masters,
the baseline and network scores against `results/metrics/`, and the dependency
contracts.

## 4. Sub-steps

One commit each; after each: ruff, `lint-imports`, the full suite, golden
masters and golden outputs, `python -m src.interfaces.cli --list`.

| # | Content | ADR |
|---|---------|-----|
| 4.0 | Golden outputs of section 3 (tests and fixtures only); report every stored file the current code does not reproduce. | |
| 4.1 | CLI skeleton: `Command`, command registry, `src/interfaces/cli.py`; `RunLauncher` port and `SubprocessLauncher` (moved from `interfaces/launch.py`, now launching the CLI); first command `train`. | 0012 |
| 4.2 | Data commands: `audit`, `select-subset`, `build-panel`, `build-features` (use cases, reporting adapters, figures). | 0013 |
| 4.3 | Model commands: `baseline`, `grid`, `seeds`. | |
| 4.4 | `ablation`, `compare`. | |
| 4.5 | `analysis` (the largest move). | |
| 4.6 | `evaluate-test`, `summarize-test`, `report-env`. | |
| 4.7 | Scripts become wrappers; `scripts/reproduce.sh` calls the CLI; README usage. | |
| 4.8 | `03_use_cases.md` (script sizes before and after, use cases, commands, measurements as before), decision log. | |

ADR 0012: Command pattern and one CLI. ADR 0013: use cases take data and
ports and return data; presentation (figures, Markdown) is infrastructure.

### Contracts

The five contracts stay. Added:

- `src.interfaces.cli` and `src.interfaces.commands` import no framework at
  module level (direct-import contract, as for the composition root), checked
  also by a test that runs `cli --list` in a fresh interpreter and finds
  neither PyTorch nor LightGBM loaded;
- `src.infrastructure.reporting` imports no model framework (forbidden
  contract);
- the hexagonal layers contract already makes application independent of the
  new reporting and launcher adapters.

## 5. Scripts, risks, and what does not change

**Scripts.** Each script becomes a wrapper of three lines that runs its
command, so the names in `docs/`, the README and the original protocol keep
working. Whether the wrappers stay after this step is a question for the
documentation step.

| Risk | Mitigation |
|------|------------|
| A stored file is not reproduced by the current code (written by an older commit). | Found in 4.0, before any move; reported; the current output becomes the fixture. |
| Figures are not pixel-identical between runs (Matplotlib, fonts). | Checked in 4.0 by running every figure twice; if they differ, only the plotted data are compared and the reason is recorded. |
| The analysis golden master on substitute inputs misses a path the real inputs would take. | Inputs cover every label, seed and window the analysis reads; coverage of the analysis use case is measured and reported. |
| The CLI loads PyTorch in a LightGBM run. | Lazy imports in commands; fresh-interpreter test; existing OpenMP tests. |
| The test safeguards are weakened by the move. | `evaluate-test` keeps the same function calls; the existing tests of `authorize_test_access`, the unlock flag and the one-time rule run against the command. |
| Output paths change. | Commands write to the same paths as the scripts; golden outputs compare by path. |

**Not changed:** forecasts, metrics, features, splits, hyperparameters,
configuration values; the stored results, saved models and data; the test
lock and the single test evaluation (no new test evaluation); the options of
every action; `docs/decisions.md`.

**Questions for review:** (1) the golden outputs of the audit, subset and panel
read every date of the raw files (section 3.1), as the original runs did:
acceptable, or should the audit golden be limited to the train-period
checks? (2) keep the script wrappers after this step, or remove them in the
documentation step?
