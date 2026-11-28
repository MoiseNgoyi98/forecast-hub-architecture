# Use cases and command line: the architecture after the scripts moved

Measured on 2026-11-28 with the same tools as `00_baseline.md`,
`01_layers.md` and `02_patterns.md`. Every output file of the moved code is
the one the scripts wrote before the move (golden outputs,
`tests/golden/README.md`); forecasts, scores, training runs and the panel
build are those of the golden masters. Plan: `step4_plan.md`; decisions:
ADR 0012 and 0013, `decision_log.md`.

## 1. Summary

| | Baseline | Patterns (02) | Use cases (now) |
|-|---------:|--------------:|----------------:|
| Dependency cycles between packages | 5 | 0 | 0 |
| Application -> infrastructure dependencies | n/a | 0 | 0 |
| Import-linter contracts | 0 | 5 | 6 |
| Scripts: files / lines | 15 / 3,684 | 15 / 3,722 | 15 / **337** (wrappers) |
| Scripts: mean maintainability index | | 55.0 | 100.0 |
| Modules in `src/` (non-empty) | 33 | 51 | 96 |
| Lines / SLOC in `src/` | 6,133 / 4,282 | 7,325 / 4,917 | 12,401 / 8,877 |
| Functions and classes in `src/` (radon blocks) | 294 | 433 | 629 |
| Average cyclomatic complexity of `src/` | 2.49 | 2.11 | 2.25 |
| Blocks of rank C in `src/` | 2 | 1 | 6 (5 moved from the scripts, all rank C there) |
| Mean maintainability index of `src/` | 66.6 | 73.3 | 74.7 |
| Tests (full suite) | 293 | 352 | 452 |
| Coverage of `src/` by the test process | 86% | 88% | 67% |
| Coverage of `src/`, commands run in the golden sandboxes included | | | **96%** |

The scripts' logic (3,385 lines) now lives in `src/`, where it is measured,
layered and tested: use cases in `application` (1,902 lines), writers,
figures and the process launcher in `infrastructure` (1,528), the command-line
interface and its commands in `interfaces` (1,371). The scripts had 86 blocks
with an average complexity of 3.80; once in `src/` the same code is split into
smaller functions, so the average of `src/` rises only from 2.11 to 2.25.

The test process alone covers less of `src/` than before because most of the
moved code runs where its outputs are checked: in the sandbox copies of the
golden outputs and of `scripts/reproduce.sh`, which are separate processes.
Measured with those processes included (section 6), coverage is 96%.

## 2. From scripts to use cases and commands

| Script (lines before -> now) | Use case (`src/application/`) | Adapters (`src/infrastructure/`) | Command |
|------------------------------|-------------------------------|----------------------------------|---------|
| `run_audit.py` (710 -> 22) | `audit.audit_data` -> `AuditReport` (domain) | `reporting/audit_report.py`, `plotting/audit.py` | `audit` |
| `select_subset.py` (158 -> 22) | `subset.select_subset` -> `SubsetChoice` | `reporting/subset.py` | `select-subset` |
| `build_panel.py` (316 -> 22) | `panel.build_clean_panel` -> `PanelBuild` | `reporting/data_card.py`, `plotting/panel.py`, `PanelSource.save` | `build-panel` |
| `build_features.py` (82 -> 22) | `features.fit_feature_scalers` -> `FeatureBuild` | `feature_store.py` | `build-features` |
| `run_baseline.py` (142 -> 22) | `baselines.evaluate_baselines` | `plotting/baselines.py` | `baseline` |
| `train.py` (141 -> 22) | `training.train_and_evaluate` (existed) | | `train` |
| `run_grid.py` (139 -> 22) | `tuning.run_grid` | `reporting/tuning.py`, `process_launcher.py` | `grid` |
| `run_seeds.py` (168 -> 22) | `tuning.run_seeds` | `reporting/tuning.py`, `ConfigSource.save_final` | `seeds` |
| `run_ablation.py` (71 -> 23), `analyze_ablation.py` (302 -> 23) | `ablation.ablation_plan`, `run_ablation`, `summary_table`, `ablation_choice`, `slices_table`, `horizon_curves` | `reporting/ablation.py`, `plotting/ablation.py` | `ablation` (`--runs-only`, `--summary-only`) |
| `compare_models.py` (178 -> 23) | `comparison.comparison_table`, `family_table`, `horizon_curves` | `reporting/comparison.py`, `plotting/comparison.py` | `compare` |
| `evaluate_test.py` (167 -> 23) | `refit.run_test_evaluation`, `evaluate_planned_run` | `process_launcher.py` (`launch_test`) | `evaluate-test` |
| `summarize_test.py` (230 -> 23) | `test_summary.*` with `analysis/holdout.py` | `reporting/holdout.py`, `plotting/holdout.py` | `summarize-test` |
| `run_analysis.py` (720 -> 23) | `analysis/model_analysis.analyse_models` (one function per analysis) | `analysis_outputs.py`, `plotting/figures.py` | `analysis` |
| `report_env.py` (198 -> 23) | `environment.compute_budget` | `reporting/environment.py` | `report-env` |

Every use case receives its data and ports as arguments and returns its
results; it names no file and imports no plotting or model library (ADR 0013).
The model analysis is the one exception to "returns its results": it writes
its 19 tables and 16 figures through the `AnalysisOutputs` port, because each
figure plots frames built half-way through its analysis (ADR 0013, last
section).

### Ports added in this step

| Port | Methods | Adapter |
|------|---------|---------|
| `RunLauncher` (new) | `launch(TrainingRun)`, `launch_test(run_name)` | `SubprocessLauncher`: `python -m src.interfaces.cli train ...` / `evaluate-test --unlock-test --only ...`, one process per run |
| `AnalysisOutputs` (new) | `save_table` and one method per kind of figure | `FileAnalysisOutputs` |
| `ResultStore` | `predictions`, `has_metrics`, `training_summary`, `summary_table` | `FileResultStore` |
| `RunRegistry` | `total_seconds`, `rows` | `CsvRunRegistry` |
| `ConfigSource` | `save_final` | `YamlConfigSource` |
| `PanelSource` | `save` | `ParquetPanelSource` |

`src/interfaces/launch.py`, which read result files by path for the batch
scripts, is removed: outside the adapters no code reads or writes a result
file.

## 3. The command-line interface (Command pattern, ADR 0012)

```
python -m src.interfaces.cli --list
python -m src.interfaces.cli <command> [options]
```

Fourteen commands, one class each in `src/interfaces/commands/`, registered
by name; the interface builds one sub-command per registered command and
logs every run with its options, duration and exit code. Commands import
their use cases and adapters when they run: listing the commands or printing
their help loads neither PyTorch nor LightGBM (tested in a fresh
interpreter). `scripts/reproduce.sh` calls the commands step by step; each
script of `scripts/` runs its command with the same options.

```mermaid
sequenceDiagram
    participant U as reproduce.sh
    participant C as cli (grid)
    participant G as run_grid (use case)
    participant L as SubprocessLauncher
    participant T as cli (train), new process
    participant R as FileResultStore
    U->>C: python -m src.interfaces.cli grid --resume
    C->>G: tuning, launcher, results, registry
    loop each grid point without results
        G->>L: launch(TrainingRun)
        L->>T: python -m src.interfaces.cli train --model ... --official
        T->>R: predictions, scores, training summary
    end
    G->>R: metrics, training_summary
    G-->>C: GridResult (table, selected)
    C->>C: write grid_val.csv, selected.yaml
```

The test evaluation keeps every safeguard, in the same order: the access
check (unlock flag, committed sources, freeze tag at HEAD), the plan, every
refit configuration rebuilt before the first run, refusal when test results
exist without `--resume`, baselines first, one process per run (which repeats
the access check).

## 4. Dependencies

### Between layers

| From \ To | domain | infrastructure | application |
|-----------|-------:|---------------:|------------:|
| application | 36 | **0** | |
| infrastructure | 40 | | **0** |
| interfaces | 3 | 77 | 21 |

Import statements per pair of layers, counted with the same method as in
`02_patterns.md` (it gives that document's numbers on the code of the
pattern step). The rise from interfaces to infrastructure (8 -> 77) is the
commands' imports of the adapters they wire; each command imports them inside
`run`. Application and infrastructure still do not know each other: a result
type that both a use case and a writer need lives in the domain
(`AuditReport`), otherwise the writer receives plain values.

```mermaid
flowchart TB
    subgraph interfaces
        cli["cli: --list, sub-commands"]
        commands["commands/* (14 Command classes)"]
        composition["composition root"]
    end
    subgraph application
        usecases["audit, subset, panel, features, baselines,<br/>tuning, ablation, comparison, refit,<br/>test_summary, environment, analysis/*"]
    end
    subgraph infrastructure
        stores["FileResultStore, CsvRunRegistry,<br/>ParquetPanelSource, YamlConfigSource"]
        launcher["SubprocessLauncher"]
        outputs["FileAnalysisOutputs"]
        reporting["reporting/* (Markdown, JSON, YAML, CSV)"]
        plotting["plotting/*"]
    end
    subgraph domain
        ports["ports: ResultStore, RunRegistry, PanelSource,<br/>ConfigSource, ModelFactory, ModelStore,<br/>RunLauncher, AnalysisOutputs"]
    end
    cli --> commands
    commands --> usecases & composition & reporting & plotting
    composition --> stores & launcher
    usecases --> ports
    stores & launcher & outputs -.implement.-> ports
    outputs --> plotting
    launcher -.new process.-> cli
```

### Contracts (`.importlinter`, run by `tests/test_architecture.py`)

The five contracts of the pattern step hold, plus one:

| Contract | Rule |
|----------|------|
| Reporting | no torch, lightgbm, sklearn, matplotlib in `src.infrastructure.reporting`, directly or indirectly |

It fails on a probe module importing Matplotlib directly, and on one
importing the plotting adapters (indirect). The rule that commands load no
framework at module level is checked by the fresh-interpreter test of
`tests/test_cli.py`; the interfaces contract already forbids direct framework
imports there.

## 5. Complexity and maintainability

Ten most complex functions of `src/`: `write_report` 20 (C), `run_test_evaluation`
14 (C), `train_model` 12 (C), `audit_data` 12 (C), `summary_table` 12 (C),
`plot_scores` 11 (C), `run_backtest` 10, `plot_grouped_bars` 10, `run_grid` 9,
`validation_tables` 9. The five new blocks of rank C come from the scripts,
where they had the same or a higher rank: `write_report` 20 (same),
`evaluate_test.main` 17 (now `run_test_evaluation` 14), `run_audit` 13 (now
`audit_data` 12), `summary_table` 12, `plot_scores` 11.

| Package | Modules | Mean MI | Lowest module |
|---------|--------:|--------:|---------------|
| domain | 18 | 73.1 | features.py 40.3 |
| application | 15 | 75.0 | ablation.py 59.5 |
| application.analysis | 6 | 67.0 | model_analysis.py 34.5 |
| infrastructure | 13 | 75.9 | lgbm.py 46.0 |
| infrastructure.plotting | 9 | 70.3 | figures.py 37.2 |
| infrastructure.reporting | 10 | 86.0 | audit_report.py 39.5 |
| infrastructure.torch | 13 | 80.2 | trainer.py 45.5 |
| interfaces | 3 | 83.6 | cli.py 72.4 |
| interfaces.commands | 9 | 62.3 | models.py 39.6 |
| **src** | **96** | **74.7** | model_analysis.py 34.5 |

The lowest modules are long, not branchy: the model analysis (ten analyses
in one module), the audit report (one Markdown document built line by line)
and the commands that print console summaries.

## 6. Tests and coverage

452 tests in the full suite (383 in the default run, 69 marked slow), 100
more than after the pattern step:

- golden outputs (`tests/test_golden_outputs.py`, 63): every script, in the
  order of `scripts/reproduce.sh`, in a sandbox copy of the project; 56 files
  compared with the repository; the model analysis, the ablation slices and
  the test-summary figure on substitute inputs from validation data only;
- `tests/test_reproduce.py` (3): `scripts/reproduce.sh` itself, for the steps
  that need no git checkout;
- the interface and its commands (`tests/test_cli.py`), the launcher command
  lines parsed back by the interface, and the use cases on in-memory ports
  (`tests/memory_ports.py`: tuning, ablation, comparison, test evaluation,
  writers).

Coverage of `src/`, measured as before (`pytest -m "" --cov=src`): 67%
(4,542 statements, 1,501 missed). Measured again with the commands that the
golden outputs run in their sandboxes (each run under `coverage run`, the
sandbox paths mapped to `src/`): **96%** (168 missed). Remaining gaps:
`infrastructure/lgbm.py` 50% (its tests run in a child process),
`interfaces/commands/holdout.py` 76% (the test evaluation with the lock open
never runs in a test), `application/training.py` 79%.

## 7. Audit problems

| ID | Status | Where it stands |
|----|--------|-----------------|
| P1 hard-coded factory | fixed (patterns step) | `Registry`, `ModelFactory`; commands use the same registry |
| P2 dependency cycles | fixed (layers step) | acyclic contract |
| P3 inverted dependencies | fixed (layers step) | hexagonal contract |
| P4 file I/O mixed with logic | **fixed** | use cases read and write through ports; the commands choose the paths and hand them to adapters; the analysis keeps its existence check of the test summary before opening the test lock (ADR 0005) |
| P5 monolithic training loop | fixed (patterns step) | observers (ADR 0008) |
| P6 business logic in scripts | **fixed** | 15 scripts of 22 or 23 lines that run their command; logic in use cases, presentation in adapters, wiring in commands (ADR 0012, 0013) |

Still to do in the documentation step: the documents and generated texts
that name the scripts (`docs/protocol.md`, `docs/analysis_notes.md`, the
data card and the audit report with their generators, the comments of
`configs/subset.yaml`, `configs/test.yaml`, `configs/analysis.yaml` and
`configs/models/lgbm.yaml`) and the `src/` line of the README structure;
whether the wrappers stay.

## 8. How to reproduce

```bash
source .venv/bin/activate
lint-imports --no-cache
pytest -q -m "" --cov=src --cov-report=term
radon raw -s src
radon cc -a -s src
radon mi -s src
python -m src.interfaces.cli --list
```
