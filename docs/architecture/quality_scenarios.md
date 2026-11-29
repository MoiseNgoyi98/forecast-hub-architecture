# Quality scenarios

Six quality attributes, each as a scenario with a measurable target. The
measured results were taken again on 2026-11-29, on the final code of the
documentation step, on the machine of
[`environment.md`](../forecasting/environment.md) (Apple M5, CPU only for every
measurement below); none is copied from an earlier step. The architecture
itself is described in [`architecture.md`](architecture.md).

| Attribute | Target | Measured | Status |
|-----------|--------|----------|--------|
| Modifiability | a new model: 1 class, 1 registration, 0 existing code files changed | 1 class, 1 registration, 0 existing code files changed | met |
| Testability | every use case runs without files or frameworks; default suite under 1 minute | no use case reads or writes a file or loads a framework; 14 of 20 use-case modules tested directly, 6 only end to end; default suite 46.8 s | partly met |
| Leakage integrity | 0 forecasts with a forbidden column or date; test period read only by the single evaluation | the 14 test modules on leakage, the lock and serving pass (198 tests); 15 test runs, all on 2026-11-16 | met |
| Reproducibility | CPU forecasts bit-identical; every run registered with commit, configuration and subset fingerprints; pipeline in one script | golden masters exact; 104 of 104 registry rows complete; `reproduce.sh` tested; container within 7.9e-8 | met |
| Behaviour preservation | 0 differences in forecasts, scores, training, panel and written files through steps 1 to 6 | 86 golden tests pass; served forecasts equal the golden master bit for bit | met |
| Performance | under 500 ms per forecast request at the 95th percentile, cold requests included | 122 ms over HTTP, 171 ms in the container | met |

## 1. Modifiability: a new forecasting model

| | |
|-|-|
| Source | a developer |
| Stimulus | adds a forecasting model |
| Environment | development, the code of the documentation step |
| Artefact | model factory and registry, evaluation harness |
| Response | the model is built from its name and scored by the harness like every other model; nothing else changes |
| Measure and target | existing code files changed: 0; new classes: 1; registrations: 1 |
| Measured | 0 / 1 / 1 |
| Status | met |

Evidence: the commit that added the example (`4974e02`), quoted from
`git show --stat`:

```
 docs/architecture/decision_log.md |  1 +
 tests/examples/drift_model.py     | 76 ++++++++++++++++++++++++++++++
 tests/test_open_closed.py         | 97 +++++++++++++++++++++++++++++++++++++++
 3 files changed, 174 insertions(+)
```

No deletion; the one existing file is the decision log, which gained one row.
`tests/examples/drift_model.py` holds the model (`DriftForecaster`, seasonal
naive with a trend fitted on the training period) and its builder, registered
with `@MODELS.register("drift")`. `tests/test_open_closed.py` (3 tests, pass):
importing the module registers the model; `RegistryModelFactory` builds it
from a configuration naming `drift`; `run_backtest` fits, guards, forecasts,
scores and registers it on in-memory ports; with its trend removed its
forecasts equal the seasonal naive's. The product is unchanged: a fresh
interpreter that loads the command line and the composition root registers
`gru`, `lgbm`, `transformer` only, and every golden master passes.

Limit: a model module is activated by being imported. In production that is
one import line beside the existing builders (`src/infrastructure/model_factory.py`)
or in the composition root; the factory does not discover modules. The other
extension points work the same way: a baseline family (`BASELINE_FAMILIES`),
a panel step (`PANEL_STEPS`), a training observer, a command (one class and
one import line in `src/interfaces/commands/__init__.py`).

## 2. Testability: a use case under test

| | |
|-|-|
| Source | a developer |
| Stimulus | tests a use case |
| Environment | development, no data, no trained model |
| Artefact | `src/application/` |
| Response | the use case runs with in-memory data and ports, without files or a model framework |
| Measure and target | use cases that need files or a framework: 0; every use case tested this way; default suite under 1 minute |
| Measured | 0 need files or a framework; 14 of 20 modules tested directly, 6 only end to end; 46.8 s |
| Status | partly met |

Evidence:

- **No framework**: the contract "Application: no ML, plotting or web
  framework, directly or indirectly" holds (`lint-imports`: 7 contracts kept).
- **No file access**: `src/application/` reads and writes no file; its one
  file operation is an existence check (`load_analysis_panel` opens the lock
  for the analysis only if the test summary exists).
- **In-memory ports**: `tests/memory_ports.py` (result store, run registry,
  launcher) and `tests/serving_fakes.py` (model store, panel source); the 8
  test modules that use them run 68 tests in 5.2 s (backtest, learned models,
  tuning, studies, test evaluation, serving, API, Open/Closed).
- **Tested directly**: 14 of the 20 use-case modules.
- **Tested only end to end**: `audit`, `subset`, `panel`, `features`,
  `baselines` and `analysis/model_analysis`. They take data frames and return
  results (no port to replace), and the golden outputs run each of them
  through its command in a sandbox and compare every file written. Nothing
  stops them from running on in-memory data, but no unit test does it yet:
  this is the gap between the measure and the target.
- **Default suite**: 435 tests in 46.8 s (75 slow tests deselected; the full
  suite, 510 tests, takes 4 min 33 s).

## 3. Leakage integrity: data after the origin

| | |
|-|-|
| Source | a model, a feature or a forecast request |
| Stimulus | asks for, or is given, data dated after its forecast origin, a column not known in advance, or the test period |
| Environment | training, evaluation and serving |
| Artefact | harness, leakage guard, panel source, forecast service |
| Response | the input is refused loudly, or the data is never read |
| Measure and target | forecasts made with a forbidden column or date: 0; reads of the test period outside the single test evaluation: 0 |
| Measured | 0; 0 |
| Status | met |

Evidence: 14 test modules, 198 tests, all passing (they also hold other tests
of the same modules):

- **Guard at run time**: `LeakageGuard` wraps every model in `run_backtest`
  and every served run in `ForecastService`; it rejects a column not known in
  advance, a past row after the origin and a forecast day beyond the horizon
  (`tests/test_leakage_guard.py`).
- **Perturbation**: every value after the origin changed, inputs identical,
  on the synthetic and the real panel (`tests/test_leakage.py`,
  `tests/test_dataset.py`); causal oil filling (`tests/test_clean.py`); the
  subset selection ignores sales after the training end
  (`tests/test_subset.py`); feature blocks hold no past-only, target or flag
  column (`tests/test_features.py`, `tests/test_ablation.py`).
- **Serving**: a copy of the panel with other 2017 sales gives the same
  forecasts; after 2016-12-31 only the known-in-advance and static columns are
  read from disk (`tests/test_serving.py`).
- **Test lock**: the locked panel stops at the validation end
  (`tests/test_panel.py`); scoring the test period raises
  (`tests/test_backtest.py`, `tests/test_leakage.py`); the base configuration
  keeps the lock closed; `evaluate-test` refuses without `--unlock-test`, with
  uncommitted sources, without the freeze tag at HEAD and when results exist
  (`tests/test_refit.py`, `tests/test_test_evaluation.py`); the analysis
  opens the lock only after the test summary exists
  (`tests/test_diagnostics.py`); `test.csv` and `sample_submission.csv` are
  refused (`tests/test_load.py`).
- **The single evaluation**: the run registry holds 24 test rows, all of
  2026-11-16: the 15 planned runs (current) and 9 rows of a first attempt
  stopped by a process crash and repeated on the fixed code (superseded;
  [`test_results.md`](../forecasting/test_results.md)). No test row was added
  by the redesign; the freeze tag does not exist in this repository, so
  `evaluate-test` refuses here.

## 4. Reproducibility: a result rebuilt

| | |
|-|-|
| Source | a reader of the results |
| Stimulus | rebuilds a forecast, a score or a file from code, configuration and seed |
| Environment | CPU, the stored data and models |
| Artefact | harness, training, pipeline, run registry |
| Response | the same values; each run traceable to its code and settings |
| Measure and target | CPU forecasts bit-identical; registry rows with commit, configuration and subset fingerprints: all; pipeline runnable in one script |
| Measured | bit-identical on this machine; 104 of 104 rows; `reproduce.sh` tested |
| Status | met |

Evidence:

- **Forecasts and scores**: `tests/test_golden_master.py` (16 tests, pass in
  1 min 59 s): 7 models x 14,000 forecasts at 10 validation origins,
  identical; validation scores of the baselines identical; scores of the
  networks within 1e-6 relative of the stored ones (stored on Apple's GPU
  backend, recomputed on the CPU: 4.9e-8 observed); LightGBM refitted from
  its frozen settings, identical forecasts and scores.
- **Training**: `tests/test_golden_training.py` (7, pass): four training runs
  on a synthetic panel give the same histories, forecasts and SHA-256 of the
  final weights and checkpoint.
- **Registry**: `results/runs/runs.csv`, 104 rows (80 validation, 24 test);
  `git_commit`, `config_hash` and `subset_hash` filled in every row.
- **Pipeline**: `scripts/reproduce.sh` runs every step in order;
  `tests/test_reproduce.py` (3, pass) runs it in a sandbox for the steps that
  need no git checkout.
- **Container**: forecasts differ from the local service by at most 7.86e-8
  relative (PyTorch's Linux and macOS CPU builds); bit-identity holds on one
  platform, not across them.

## 5. Behaviour preservation: the architecture changes

| | |
|-|-|
| Source | the redesign |
| Stimulus | code moved into layers, patterns, use cases, commands, an API |
| Environment | every commit of steps 1 to 6 |
| Artefact | the whole code base |
| Response | the same forecasts, scores, training runs, panel and written files |
| Measure and target | differences: 0 |
| Measured | 0 |
| Status | met |

Evidence, on the final code: the golden masters (16), the training and panel
golden masters (7) and the golden outputs (63) pass, 86 tests. The golden
outputs run every command of the pipeline in a sandbox copy of the project
and compare the 56 files they write with the repository (exactly, apart from
four fields that record when or where a run happened,
[`tests/golden/README.md`](../../tests/golden/README.md)), plus the analysis,
ablation-slice and test-summary outputs on substitute inputs from validation
data. The forecast service returns the golden-master forecasts bit for bit
(`tests/test_serving.py`, 4 runs x 10 origins x 50 series). The golden
masters were recorded before the first change (ADR 0001) and the golden
outputs with the original programs before their code moved
([`decision_log.md`](decision_log.md)); neither was rebuilt since. Five
stored files changed on purpose, each with the code that writes it, in the
documentation step: the provenance line of the audit report and of the data
card names the command (and the data card the current module of the schema), and
the header of `configs/final/*.yaml` names the new location of the protocol
(ADR 0017). The golden outputs compare them exactly, and every value is
unchanged.

## 6. Performance: a forecast request

| | |
|-|-|
| Source | a client |
| Stimulus | requests the forecast of one series, one model, one origin |
| Environment | the service started (networks and panel loaded), CPU only, normal load (one client) |
| Artefact | REST API and forecast service |
| Response | 28 daily forecasts |
| Measure and target | latency at the 95th percentile, cold requests included: under 500 ms |
| Measured | 122.0 ms over HTTP; 171.3 ms in the container |
| Status | met |

Evidence: `tests/api_timing.py`, 200 seeded requests over six models (seed
means, a single run, baselines), random series and origins; half ask for a new
model and origin (the 50 series of that origin are forecast: cold), half
repeat one (cache). Milliseconds:

| Where | Cold p50 | Cold p95 | Cached p50 | Cached p95 | All p95 | Slowest |
|-------|---------:|---------:|-----------:|-----------:|--------:|--------:|
| test client (`tests/test_api_timing.py`) | 39.8 | 120.7 | 1.1 | 1.5 | 118.9 | 148.9 |
| HTTP, `cli serve` | 40.8 | 122.0 | 1.1 | 1.5 | 121.3 | 154.3 |
| HTTP, container (`tests/test_container.py`) | 61.6 | 171.3 | 2.0 | 2.6 | 167.7 | 228.5 |

The container image, built locally and not pushed, is 1,185 MiB unpacked
(1.16 GiB, 1.24 GB).

## How to measure again

```bash
source .venv/bin/activate
pytest -q                                    # default suite and its time
pytest -q -m "" tests/test_golden_master.py tests/test_golden_training.py tests/test_golden_outputs.py
pytest -q -m "" tests/test_leakage.py tests/test_leakage_guard.py tests/test_serving.py
pytest -q -m "" -s tests/test_api_timing.py
python -m src.interfaces.cli serve --port 8765 &
python -m tests.api_timing http://127.0.0.1:8765
pytest -q -m "" -s tests/test_container.py   # needs Docker
git show --stat 4974e02
```
