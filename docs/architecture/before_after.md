# Before and after

The code of the forecasting study at the start of the redesign and after each
step, measured with the same tools. The baseline, layers, patterns, use-case
and API columns are the last commit of each step (`c0506b6`, `7d11f22`,
`fd6c540`, `cb9bfd8`, `028dd08`), measured again from an archive of that
commit; the final column is the code at the end of the documentation step,
measured on 2026-11-29. Nothing in this table changed a forecast, a score or a
written file (behaviour preservation, [`quality_scenarios.md`](quality_scenarios.md)).

| | Baseline (00) | Layers (01) | Patterns (02) | Use cases (03) | API (04) | Final |
|-|-------------:|------------:|--------------:|---------------:|---------:|------:|
| Dependency cycles between packages | 5 | 0 | 0 | 0 | 0 | 0 |
| Application -> infrastructure dependencies | n/a | 11 | 0 | 0 | 0 | 0 |
| Import-linter contracts | 0 | 4 | 5 | 6 | 7 | 7 |
| Entry points | 15 scripts | 15 scripts | 15 scripts | 14 commands (15 script wrappers) | 16 commands, REST API (15 script wrappers) | 16 commands, REST API |
| Script files / lines | 15 / 3,684 | 15 / 3,687 | 15 / 3,722 | 15 / 337 | 15 / 337 | 0 (`reproduce.sh` only) |
| Modules in `src/` (non-empty) | 33 | 40 | 51 | 88 | 94 | 94 |
| Lines / SLOC in `src/` | 6,133 / 4,282 | 6,248 / 4,332 | 7,325 / 4,917 | 12,401 / 8,877 | 13,091 / 9,358 | 13,102 / 9,368 |
| Functions and classes (radon blocks) | 294 | 294 | 433 | 629 | 671 | 671 |
| Average cyclomatic complexity | 2.49 | 2.49 | 2.11 | 2.25 | 2.23 | 2.23 |
| Blocks of rank C or worse | 2 | 2 | 1 | 6 | 6 | 6 |
| Mean maintainability index (non-empty modules) | 66.6 | 70.0 | 73.3 | 72.5 | 72.6 | 72.6 |
| Coverage of `src/` | 86% | 86% | 88% | 67% (test process), 96% (sandboxes measured by hand) | not measured | **98%** (subprocesses included) |
| Tests, default / full suite | 293 / 293 | 308 / 311 | 349 / 352 | 383 / 452 | 425 / 500 | 435 / 510 |
| Audit problems open (P1 to P6) | 6 | 4 (P1, P4 reduced, P5, P6) | 1 (P6) | 0 | 0 | 0 |

## What each row says

**Dependency cycles, application -> infrastructure, contracts.** The five
cycles of the starting code (two groups of packages: models, evaluation,
training and analysis; data and utilities) were removed by moving code into four layers; the eleven
dependencies of the use cases on adapters that this left were replaced by
ports in the patterns step. Since then, the contracts keep both at zero: a
change that brings one back fails the test suite. The seventh contract keeps
the REST API away from the adapters.

**Entry points and scripts.** The two scripts of more than 700 lines
(`run_audit.py`, `run_analysis.py`, audit problem P6) and the thirteen others
became use cases, adapters and commands in the use-case step; the scripts
were then three-line wrappers kept until the golden outputs ran on the
commands, and were removed in the documentation step (ADR 0017). Before the
use-case step the scripts changed only where the modules they import moved
(3,684 to 3,722 lines).

**Size.** `src/` grew from 4,282 to 9,368 SLOC. The largest part is the
scripts' code (3,385 lines moved in the use-case step), now measured and
layered inside `src/`; the rest are the ports
and adapters of the patterns step, the use cases and commands, and the
forecast service and REST API (about 480 SLOC). From the API step to the end,
SLOC changed by 10: the path of the forecasting documents and the
docstrings that name the commands.

**Complexity.** The patterns step lowered the average from 2.49 to 2.11 by
splitting the training loop, the factory and the panel build into small
units. It rose to 2.25 when the scripts' code, 3.80 on average, entered
`src/`, and the API step brought it to 2.23. The six blocks of rank C are the
data audit (`audit_data` 12, `write_report` 20), the epoch loop
(`train_model` 12), the test evaluation (`run_test_evaluation` 14) and two
functions of the comparison and holdout presentation (`summary_table` 12,
`plot_scores` 11); five of them came from the scripts, where they were
already rank C. None reached rank D.

**Maintainability.** The mean index rose from 66.6 to 73.3 through the
layers and patterns steps and settled at 72.6 once the scripts' code was
measured inside `src/`; the lowest modules are the model analysis (34.5), the
figure helpers (37.2) and the audit report writer (39.5), all long sequences
of tables and figures rather than branching logic. The use-case document
reported 96 modules and 74.7: it counted the package `__init__.py` files that
hold only a docstring (index 100). This table uses the definition of the
baseline, modules with at least one line of code, for every column.

**Coverage.** Until the patterns step the test process ran nearly all the
code. From the use-case step on, most commands are checked where their
outputs are compared, in sandbox copies run as separate processes; the test
process alone saw 67%, a hand measurement with the sandboxes 96%. Coverage
now follows every subprocess (`.coveragerc`) and gives one figure, 98%
(4,835 statements, 99 missed). The two modules below 80% are by design: the
test evaluation with the lock open (`commands/holdout.py`, 76%) and the
training entry that runs only inside a real launch (`application/training.py`,
79%).

**Tests.** 293 to 510. The added tests are the golden masters (forecasts,
scores, training runs, the panel) and golden outputs (every written file),
the guard and lock tests, the use cases on in-memory ports, the command line,
the service, the API, the container, the Open/Closed demonstration and the
reference and link checks. The slow ones (golden outputs, LightGBM refit,
container, latency) are left out of the default run, which stays under a
minute.

**Audit problems.**

| ID | Problem | Fixed in | How |
|----|---------|----------|-----|
| P1 | model chosen by an if/else on its name | patterns | `Registry`, `ModelFactory` (ADR 0006) |
| P2 | dependency cycles | layers | four layers; acyclic contract (ADR 0002) |
| P3 | inverted dependencies | layers | project root in `infrastructure/paths.py`; hexagonal contract |
| P4 | file input and output mixed with logic | patterns (domain, application), use cases (scripts) | ports and adapters (ADR 0005, 0013); one existence check of the test summary remains, before the analysis opens the lock |
| P5 | monolithic training loop | patterns | observers (ADR 0008) |
| P6 | business logic in scripts | use cases, documentation | use cases and commands (ADR 0012, 0013); wrappers removed (ADR 0017) |

The items the audit listed as missing are in place: a single command line
(16 commands), a REST API and a container (ADR 0015, 0016), automatic
dependency rules (7 contracts) and the architecture documentation
([`architecture.md`](architecture.md)).

## How to measure again

```bash
source .venv/bin/activate
lint-imports --no-cache
pytest -q                     # default suite
pytest -q -m "" --cov         # full suite and coverage, subprocesses included
radon raw -s src              # lines and SLOC
radon cc -a -s src            # blocks, average complexity, ranks
radon mi -j src               # maintainability index per module (mean over modules with SLOC > 0)
```

An earlier column is measured the same way on an archive of its commit, for
example `git archive cb9bfd8 | tar -x -C /tmp/use_cases`.
