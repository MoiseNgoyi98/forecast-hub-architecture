# ADR 0017: One entry point, the command line; script wrappers removed

- Status: accepted
- Date: 2026-11-29

## Context

Since the use-case step (ADR 0012, 0013), every step of the pipeline is a
command of `python -m src.interfaces.cli`, and the fifteen programs of
`scripts/` had become three-line wrappers that pass their arguments to a
command. They were kept so that the golden outputs, recorded with the
original programs, could prove that the commands write the same files. Two
entry points for one action leave every document with a choice of names, and
46 files named a program of `scripts/`.

## Decision

- **The golden outputs run the commands**: `tests/golden_outputs.py` calls
  `src.interfaces.cli.main` in the sandbox, in the order and with the options
  of the recorded runs, and now also fails on a non-zero exit code (the
  wrappers' return value was ignored). This change came first, with the
  wrappers still present: the 63 golden outputs passed unchanged. The refit
  tests run `evaluate-test` instead of its wrapper.
- **The fifteen wrappers are removed**; `scripts/` keeps `reproduce.sh`, which
  already called the commands.
- **References**, by kind:

  | Kind | Treatment |
  |------|-----------|
  | Living documents (README, protocol, analysis notes, golden-output notes, pipeline diagrams), docstrings and comments | name the command |
  | Generated texts (audit report, data card) | writer and stored file changed together (the golden outputs compare them exactly); the data card also names `src/domain/schema.py` instead of `src/data/schema.py` |
  | Configuration comments (`analysis.yaml`, `test.yaml`, `models/lgbm.yaml`) | name the command; configuration fingerprints cover the parsed settings, so none changes |
  | `configs/subset.yaml` | kept byte for byte: its fingerprint is in every registered run and in the environment record. The writer's header names the command for a future selection; the golden comparison skips the header line |
  | Records of earlier steps (`docs/architecture/` 00 to 04, step plans, ADRs, this log; `docs/decisions.md`) | kept: they describe the code of their date |

- **Kept that way by a test** (`tests/test_references.py`): no living file
  names a former program, `scripts/` holds `reproduce.sh` only, and every
  relative link of the README and of `docs/` resolves.

| Former program | Command |
|----------------|---------|
| `run_audit.py` | `audit` |
| `select_subset.py` | `select-subset` |
| `build_panel.py` | `build-panel` |
| `build_features.py` | `build-features` |
| `run_baseline.py` | `baseline` |
| `train.py` | `train` |
| `run_grid.py` | `grid` |
| `run_seeds.py` | `seeds` |
| `compare_models.py` | `compare` |
| `run_ablation.py` | `ablation --runs-only` |
| `analyze_ablation.py` | `ablation --summary-only` |
| `evaluate_test.py` | `evaluate-test` |
| `summarize_test.py` | `summarize-test` |
| `run_analysis.py` | `analysis` |
| `report_env.py` | `report-env` |

## Alternatives considered

- **Keep the wrappers**: no file to change, but two names for every action,
  and wrappers that no test would run any more.
- **Rewrite the records of earlier steps**: one vocabulary everywhere, but the
  measurements of each step would no longer describe the code they measured.
- **Rewrite the header of `configs/subset.yaml`**: the fingerprint of the
  frozen subset would change, and with it the link between every registered
  run and the subset it used.

## Consequences

- One way to run each action: `python -m src.interfaces.cli <command>`, or
  `scripts/reproduce.sh` for the whole pipeline.
- The golden outputs no longer depend on files outside `src/` to run.
- The former names remain only in the records and in the table above.
