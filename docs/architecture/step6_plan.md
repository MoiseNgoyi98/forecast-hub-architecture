# Documentation and final consolidation: plan

Goal: one coverage figure for `src/`, a single architecture document as the
entry point for a reader, the quality scenarios with measured results, a
demonstration that a new model needs no change to existing code, one
before/after table, and a clean repository: no script wrappers, every living
document pointing at the command line, and the documents of the forecasting
project separated from those of the architecture. No forecast, score, model,
panel or configuration value changes; no training and no test evaluation.

## 0. Facts checked before planning

| Fact | Value | Consequence |
|------|-------|-------------|
| Files naming a script (`scripts/*.py` or a script file name) | 46, outside `scripts/` and the local files outside the repository (plus the golden runner, which builds the script paths) | sorted in section 6.2: living documents updated, historical records kept |
| Tests that run the scripts | `tests/golden_outputs.py` (all 15 through `SCRIPT_RUNS`), `tests/test_refit.py` (2) | the golden runner switches to the commands before the wrappers go |
| Generated texts naming a script | `docs/audit_report.md`, `docs/data_card.md` (which also names the old module `src/data/schema.py`), `configs/subset.yaml` header | generators and stored files change together; `subset.yaml` is a special case (section 6.2) |
| `configs/subset.yaml` | fingerprinted byte for byte (`subset_hash`) in every registry row and in `docs/environment.md` | editing its header comment would change the fingerprint of the frozen subset |
| Other configuration comments naming scripts | `configs/analysis.yaml`, `configs/test.yaml`, `configs/models/lgbm.yaml` | parsed, not hashed byte for byte (`config_hash` covers the parsed settings): comments can change |
| Model registration | `MODELS` registry (`src/infrastructure/model_factory.py`), decorator `@MODELS.register(name)`; a module registers when it is imported | basis of the Open/Closed demonstration (section 4) |
| Coverage | 67% in the test process; 96% when the sandboxed commands were measured by hand (`03_use_cases.md`) | section 1 |
| Diagram renderer | none installed (`mmdc` absent; a download was refused in step 4) | question 4 |
| Documents of the forecasting project | `docs/decisions.md`, `protocol.md`, `data_card.md`, `audit_report.md`, `ablation_notes.md`, `analysis_notes.md`, `test_results.md`, `compute_budget.md`, `environment.md`, `docs/figures/` (pipeline, protocol timeline, network diagram) | section 6.3 |

## 1. One coverage figure

Coverage follows every Python subprocess the tests start (golden-output
sandboxes, the `reproduce.sh` sandbox, the LightGBM worker, the
fresh-interpreter checks), and the sandbox copies of `src/` are mapped back to
`src/`.

- `.coveragerc`: `[run] source = src`, `parallel = true`, `patch = subprocess`
  (coverage 7.17 starts measuring in every Python subprocess); `[paths]`
  maps `*/sandbox/src/` and `*/tmp*/src/` to `src/`.
- If `patch = subprocess` misses a process (the sandboxes pass their own
  environment), the entry points the tests start
  (`tests/golden_outputs.py`, `tests/lgbm_worker.py`) call
  `coverage.process_startup()`, which does nothing outside a coverage run.
- Command: `pytest -m "" --cov --cov-report=term` (pytest-cov combines the
  data files). The figure is checked against the hand measurement of step 4
  (96%) and reported once, with the modules still below 80% and why.
- The container is not measured (another interpreter, another file system);
  its behaviour is compared with the local service instead.

## 2. Architecture document (`docs/architecture/architecture.md`)

The entry point for a reader; the measurement documents (00 to 04) stay as
the record of each step.

1. **Purpose and scope**: what the system does, what it never does (test
   lock, no retraining in serving).
2. **C4 model** (Mermaid):
   - system context: user, Kaggle files, the system, the container runtime;
   - containers: command line, REST API (container), files (raw data, panel,
     models, results, configurations);
   - components: one diagram per layer (domain rules and ports; use cases;
     adapters; interfaces: commands, API, composition root).
3. **Dependency rule** with the 7 contracts and what each one prevents.
4. **Patterns**: one class diagram each, reused from `02_patterns.md` and
   completed: Strategy and Adapter, Factory and Registry, Builder, Template
   Method, Observer, Decorator, Pipeline, Repository (ports), Command,
   Facade; each with the problem it solves and its ADR.
5. **Sequences**: a backtest run (from `02_patterns.md`), a forecast request
   through the API (from `04_api.md`), the test evaluation with its checks.
6. **Data rules**: periods, test lock, availability of columns, leakage
   guard, serving rules.
7. **ADR index**: 0001 to 0017, one line each.
8. **Map of the documentation**: where each document is and what it is for;
   the table of former script names and their commands.

## 3. Quality scenarios (`docs/architecture/quality_scenarios.md`)

Each: source, stimulus, environment, response, measure, target, measured
result, evidence.

| Scenario | Stimulus | Measure and target | Evidence |
|----------|----------|--------------------|----------|
| Modifiability | a developer adds a forecasting model | files changed outside the new module: 0; new classes: 1; registrations: 1 | section 4: test and commit diff |
| Testability | a use case is tested | every use case runs on in-memory ports (no file, no framework); default suite under 1 minute | `tests/memory_ports.py`, `tests/serving_fakes.py`, suite times |
| Leakage integrity | a model asks for, or a request reaches, data after its origin or after the validation end | 0 forecasts with forbidden columns or dates; test period never read outside the single evaluation | `LeakageGuard` in harness and service; leakage and perturbation tests; `known_future` column test; lock tests |
| Reproducibility | a result is rebuilt from code, configuration and seed | CPU forecasts bit-identical; every run registered with commit, configuration and subset fingerprints; pipeline in one script | golden masters, run registry, `reproduce.sh` test, container |
| Behaviour preservation | the architecture changes | 0 differences in forecasts, scores, training runs, panel and every written file, through steps 1 to 6 | golden masters (forecasts, training, panel), golden outputs (63) |
| Performance | a client requests a forecast | under 500 ms at the 95th percentile on the CPU | `tests/api_timing.py`: 137 ms local, 178 ms container |

The measured values are taken again at the end of step 6, not copied.

## 4. Open/Closed demonstration

Claim: a new forecasting model is one new class and one registration; no
existing file changes, and no reported result or served model changes.

- **Example model**, in a new module outside the product:
  `tests/examples/drift_model.py`, a seasonal-naive forecast with a linear
  drift (a `Forecaster` with `fit` and `predict`) and its builder registered
  with `@MODELS.register("drift")`.
- **Test** `tests/test_open_closed.py` (new): importing the module registers
  the model; `RegistryModelFactory` builds it from a configuration naming
  `drift`; `run_backtest` scores it on the synthetic panel through in-memory
  ports, with the leakage guard, like every model; the forecasts pass the
  harness checks. The registry is restored afterwards, so no other test sees
  the model.
- **Diff**: the sub-step's commit adds two files and modifies none; its
  `git show --stat` is quoted in `quality_scenarios.md`.
- **Unchanged**: the product's model list (`MODELS.names()` outside the test),
  the trainable models (`configs/models/`), the served catalogue (from
  `configs/test.yaml`), every golden master.
- **Honest limit**, stated in the document: in production a new model module
  is activated by being imported; that is one import line in the model
  factory or the composition root, unless the factory discovers the modules
  of a package (question 6). The other extension points behave the same way:
  a baseline family (`BASELINE_FAMILIES`), a panel step (`PANEL_STEPS`
  argument), a training observer, a command (one class; one import line in
  `src/interfaces/commands/__init__.py`).

## 5. Before/after (`docs/architecture/before_after.md`)

One table, columns baseline (00), layers (01), patterns (02), use cases (03),
API (04), final: dependency cycles; contracts; application -> infrastructure
dependencies; script files and lines; modules and SLOC of `src/`; average
complexity and blocks of rank C; mean maintainability; coverage (one figure,
section 1); tests (default and full); audit problems P1 to P6 with their
status. Each row followed by one or two sentences on what changed and why
(for example: complexity rose from 2.11 to 2.25 when the scripts' code, 3.80
on average, entered `src/`). Final values measured at the end of the step
with the commands of section 7 of `03_use_cases.md`.

## 6. Clean-up

### 6.1 Remove the script wrappers

- The golden runner runs the commands (`python -m src.interfaces.cli
  <command>` in the sandbox, same order and options as `reproduce.sh`; the
  git check and launches refused as today); the expected files and
  comparison rules do not change. This change comes first, with the wrappers
  still present, and the golden outputs must pass before any wrapper is
  removed.
- `tests/test_refit.py`: the refusal without `--unlock-test` and the
  no-PyTorch check use the command instead of `scripts/evaluate_test.py`.
- Then the 15 wrappers are removed; `scripts/` keeps `reproduce.sh` only.

### 6.2 References to the scripts

| Kind | Files | Treatment |
|------|-------|-----------|
| Living documents | `README.md`, `docs/protocol.md`, `docs/analysis_notes.md`, `tests/golden/README.md`, `docs/figures/pipeline*.mmd` | rewritten with the commands |
| Generated texts | audit report and data card: their writers in `src/infrastructure/reporting/` and the stored files, changed together (the golden outputs compare them exactly); the data card also names `src/domain/schema.py` instead of `src/data/schema.py` | updated |
| Configuration comments | `configs/analysis.yaml`, `configs/test.yaml`, `configs/models/lgbm.yaml` | updated (comments are not part of any hash) |
| Frozen subset | `configs/subset.yaml` header "Written by scripts/select_subset.py" | kept byte for byte (question 1); the writer's header names the command for future selections, and the golden comparison of this file also excludes its first comment line, documented |
| Historical records | `00` to `04` measurement documents, step plans, ADRs, `decision_log.md`, `docs/decisions.md` | kept: they describe the code of their date (question 2); `architecture.md` maps each former script to its command |

A test checks that no living document, configuration comment or test names a
script file, and that every relative link in `README.md` and `docs/` resolves.

### 6.3 Documents of the forecasting project

Moved with `git mv` (content unchanged, history kept) to `docs/forecasting/`:
`decisions.md`, `protocol.md`, `data_card.md`, `audit_report.md`,
`ablation_notes.md`, `analysis_notes.md`, `test_results.md`,
`compute_budget.md`, `environment.md`, and `docs/figures/` to
`docs/forecasting/figures/`.

Why: `docs/` then holds two clearly separate sets, the forecasting study
(protocol, data, results; its decision log frozen) and the architecture
(`docs/architecture/`). The architecture documents cite the forecasting ones
as the specification the code preserves; a reader of either set no longer
has to tell them apart file by file.

Consequences handled in the same sub-step: the output paths of the commands
that write four of them (`audit`, `build-panel`, `report-env`), the golden
expected paths, the links of the README and between documents, and the
header "see docs/protocol.md" that the `seeds` command writes into
`configs/final/*.yaml` (writer and the three stored files together; these
files are parsed, so no hash changes). The local files outside the repository
name `docs/decisions.md`: question 5.

### 6.4 README

Rewritten for this project: purpose; the architecture in one diagram
(layers and entry points); installation; the command line (pipeline with
`reproduce.sh`, single commands); the API and the container; tests, contracts
and measurements (default and full suite, `lint-imports`, coverage); a map of
the documentation; the forecasting results in a short section linking to
`docs/forecasting/`.

### 6.5 Remaining items

- Starlette's warning on httpx: switch the test client to `httpx2` if the
  tests pass unchanged with it (development dependency only); otherwise keep
  httpx and record why.
- Diagrams: every Mermaid source rendered (question 4).

## 7. Sub-steps

One commit each; after each: ruff, `lint-imports`, the full suite,
`cli --list`.

| # | Content | ADR |
|---|---------|-----|
| 6.0 | Coverage across subprocesses; one figure. | |
| 6.1 | Open/Closed example and test (new files only). | |
| 6.2 | Golden runner and refit tests on the commands; then the wrappers removed; references (6.2 table); reference and link test. | 0017 Script wrappers removed, one entry point |
| 6.3 | Forecasting documents moved to `docs/forecasting/`; paths, links, generated headers. | (in 0017) |
| 6.4 | `architecture.md` (C4, contracts, patterns, sequences, ADR index, documentation map); diagrams rendered. | |
| 6.5 | `quality_scenarios.md` with the measured results. | |
| 6.6 | `before_after.md`, README rewritten, final measurements, decision log; httpx item. | |

## 8. Risks

| Risk | Mitigation |
|------|------------|
| The golden runner on the commands misses a difference the scripts had (argument parsing, working directory) | runner changed first with the wrappers still present; golden outputs must pass before removal |
| Moving documents breaks links or output paths | link test over `README.md` and `docs/`; golden outputs compare by the new paths; generators and stored files moved together |
| A frozen artefact changes by accident (subset fingerprint, configurations) | `configs/subset.yaml` kept byte for byte; registry identity check of the golden outputs; configuration hashes unchanged (parsed settings) |
| Coverage across subprocesses double counts or misses files | paths mapping tested on the figure of step 4 (96%); modules listed by coverage checked against `src/` |
| The Open/Closed example leaks into other tests or into the product | example under `tests/`; registry restored after the test; golden masters and catalogue tests unchanged |
| Diagrams cannot be rendered | Mermaid sources render on GitHub and in the editor; PNGs only if a renderer is allowed (question 4) |

## 9. What does not change

Forecasts, scores, models, panel and every configuration value; the stored
results; the test lock and the single test evaluation; the commands and
their options; the REST API and the container; the golden fixtures; the
content of `docs/decisions.md` and of the other forecasting documents (moved,
not edited, apart from the references of 6.2).

## 10. Questions for review

1. **`configs/subset.yaml`**: keep the frozen file byte for byte, its header
   still naming the former script (recommended: its fingerprint is in every
   registry row and in `docs/environment.md`), or rewrite the header to the
   command (the fingerprint of the frozen subset changes)?
2. **Historical records** (00 to 04, step plans, ADRs, decision logs): keep
   the names of their date, with a script-to-command table in
   `architecture.md` (recommended), or rewrite them too?
3. **Forecasting documents**: move them to `docs/forecasting/` (recommended,
   section 6.3), or keep them in `docs/` with an index?
4. **Rendering diagrams**: allow `@mermaid-js/mermaid-cli` through `npx` (a
   download), or its Docker image (also a download), or keep Mermaid sources
   only (rendered by GitHub and the editor)?
5. **Local files outside the repository** name `docs/decisions.md`:
   update those paths after the move, or leave them as they are?
6. **Activation of a new model in production**: keep the one import line
   (recommended: explicit, and the demonstration stays a new-files-only
   change), or add discovery of the modules of a model package to the factory
   (no line to add, one more mechanism)?
