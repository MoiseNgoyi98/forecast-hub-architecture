# forecast-hub

Daily sales forecasts for 50 store-family series of the Corporación Favorita
data (10 stores, 5 product families), 7, 14 and 28 days ahead: a clean panel
built from the Kaggle files, seasonal-naive baselines, a GRU, a compact
Transformer and LightGBM evaluated on rolling origins, one locked test
evaluation, and a REST API that serves the frozen models.

The code is a layered (hexagonal) redesign of a forecasting study, done
without changing a single forecast, score or written file: every step was
checked against golden masters recorded before the first change. The study
itself (protocol, data, results) is in [`docs/forecasting/`](docs/forecasting/protocol.md);
the architecture is in [`docs/architecture/architecture.md`](docs/architecture/architecture.md).

## Architecture

![Layers and entry points](docs/architecture/diagrams/overview.png)

- **domain**: the rules of the study (periods and the test lock, column
  availability, metrics, the baselines, the leakage guard) and the ports
  through which everything else is reached. No framework, no file access.
- **application**: the use cases (panel, training and backtest, tuning,
  ablation, test evaluation, analysis) and the forecast service. They take
  data and ports and return results.
- **infrastructure**: the adapters: files, Parquet, YAML, the run registry,
  PyTorch, LightGBM, figures and generated documents.
- **interfaces**: the command line, the REST API and the composition root,
  the one place that builds adapters.

Seven import contracts keep the dependencies pointing inwards
(`lint-imports`, also run by the test suite). Patterns, sequences, data rules
and the 17 architecture decision records: [`architecture.md`](docs/architecture/architecture.md).

## Installation

Python 3.11 and [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements-dev.txt     # requirements.txt plus the test and measurement tools
```

## Data

The Kaggle data may not be redistributed: `data/` is not under version
control and is never copied into the container.

1. Join the Kaggle competition
   [store-sales-time-series-forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
   (accept the rules on the competition page).
2. Put your Kaggle API token in `~/.kaggle/kaggle.json` (never commit it).
3. Download and unzip into `data/raw/`:

```bash
kaggle competitions download -c store-sales-time-series-forecasting
unzip store-sales-time-series-forecasting.zip -d data/raw/
rm store-sales-time-series-forecasting.zip
```

The pipeline reads `train.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`
and `transactions.csv`. **`test.csv` and `sample_submission.csv` are never
read** (the code refuses them): they belong to the Kaggle submission. The test
period is the last part of `train.csv`, 2017-01-01 to 2017-08-15.

## Command line

Every action is a command of one interface:

```bash
python -m src.interfaces.cli --list              # the 16 commands
python -m src.interfaces.cli train --help        # options of one command
python -m src.interfaces.cli train --model gru --group B
python -m src.interfaces.cli compare --runs naive_lag364 gru_B lgbm_B
```

`scripts/reproduce.sh` runs the whole pipeline in order, from the raw files
to the analysis:

```bash
bash scripts/reproduce.sh                   # every step except the test evaluation
bash scripts/reproduce.sh --list            # the steps
bash scripts/reproduce.sh --only analysis   # one step (or --skip grid,seeds)
```

| Step | Command |
|------|---------|
| data audit | `audit` |
| subset of 10 stores x 5 families, chosen on train | `select-subset` |
| clean daily panel and data card | `build-panel` |
| features, scalers fitted on train | `build-features` |
| seasonal-naive baselines | `baseline [--official]` |
| one training run | `train --model ... [--group] [--set] [--seed] [--official]` |
| tuning grid | `grid [--models] [--resume]` |
| seeds and model selection | `seeds [--resume]` |
| comparison | `compare [--runs]` |
| feature ablation | `ablation [--models] [--resume] [--runs-only \| --summary-only]` |
| test evaluation | `evaluate-test --unlock-test [--resume]` |
| test summary | `summarize-test` |
| model analysis | `analysis` |
| environment and compute budget | `report-env` |
| one forecast | `forecast --store ... --family ... [--model] --origin ...` |
| REST API | `serve [--host] [--port]` |

The test evaluation is locked: it runs only with `--unlock-test`, on the
commit tagged `pre-test-freeze`, with no uncommitted source change, and
refuses a second evaluation once test results exist
([`protocol.md`](docs/forecasting/protocol.md)). It was run once, on
2026-11-16; its results are in `results/test/`.

## Forecast service, REST API and container

The final models answer forecast requests for one series, one model and one
origin up to the validation end (2016-12-31): forecasts only, never training
or scoring, and no sales after the validation end.

```bash
python -m src.interfaces.cli forecast --store 44 --family "GROCERY I" --origin 2016-12-31
python -m src.interfaces.cli serve       # http://127.0.0.1:8000, interactive docs at /docs
curl -X POST http://127.0.0.1:8000/forecast -H "content-type: application/json" \
  -d '{"store_nbr": 44, "family": "GROCERY I", "model": "gru_B", "origin": "2016-12-31"}'
```

Endpoints: `GET /health`, `GET /models` (LightGBM is listed but refused with
409: no saved model), `GET /series`, `POST /forecast`. The container holds
the code only; the panel and the models are mounted read-only:

```bash
docker build -t forecast-hub-api .
docker run --rm -p 8000:8000 \
  -v "$PWD/data/processed:/app/data/processed:ro" \
  -v "$PWD/models:/app/models:ro" \
  forecast-hub-api                       # or: docker compose up --build
```

The image is 1,185 MiB unpacked (1.16 GiB, 1.24 GB), CPU-only PyTorch. A cold
request (a new model and origin) takes 122 ms at the 95th percentile over
HTTP, 171 ms in the container; details in [`04_api.md`](docs/architecture/04_api.md).

## Tests and measurements

```bash
pytest -q                          # default suite: 435 tests, under a minute
pytest -q -m ""                    # full suite: 510 tests, about 5 minutes
pytest -q -m "" --cov              # coverage of src/, subprocesses included (.coveragerc)
lint-imports                       # the seven dependency contracts
radon cc -a -s src; radon mi -s src
```

The full suite includes the golden masters (forecasts, scores, training runs
and the panel, compared exactly), the golden outputs (every command of the
pipeline run in a sandbox copy of the project, every written file compared),
the leakage and test-lock tests, and the container (skipped without Docker).
Tests that need `data/` or `models/` are skipped when they are missing.
Measured results of the six quality attributes:
[`quality_scenarios.md`](docs/architecture/quality_scenarios.md); the code
before and after the redesign: [`before_after.md`](docs/architecture/before_after.md).

## Forecasting results

Test period 2017-01-01 to 2017-08-15 (200 daily origins), evaluated once
after every setting was frozen. WAPE = total absolute error / total actual
sales over the scored rows (lower is better); learned models: mean ± std over
3 seeds, refitted on train + validation. Gain = relative WAPE reduction
against `naive_lag7` (the last observed value of the same weekday).

| model | seeds | WAPE h = 7 | WAPE h = 14 | WAPE h = 28 | gain vs naive_lag7, h = 7 | gain vs naive_lag7, h = 14 | gain vs naive_lag7, h = 28 |
|---|---|---:|---:|---:|---:|---:|---:|
| `naive_lag7` | 1 | 0.1790 | 0.1769 | 0.1551 | reference | reference | reference |
| `naive_mean4w` | 1 | 0.1501 | 0.1476 | 0.1521 | +16.1% | +16.6% | +1.9% |
| `gru_B` | 3 | 0.1151 ± 0.0051 | 0.1169 ± 0.0054 | 0.1168 ± 0.0045 | +35.7% | +33.9% | +24.7% |
| `transformer_B` | 3 | 0.1172 ± 0.0023 | 0.1181 ± 0.0022 | 0.1171 ± 0.0023 | +34.5% | +33.3% | +24.5% |
| `lgbm_B` | 3 | 0.1197 ± 0.0004 | 0.1199 ± 0.0005 | 0.1191 ± 0.0008 | +33.1% | +32.2% | +23.2% |

Main model: **GRU**, chosen on the validation period before the test period
was opened (pre-registered rule: the GRU and the Transformer differed by less
than the spread over seeds, so the simpler model was kept). Source:
`results/test/test_summary.csv`; details in
[`test_results.md`](docs/forecasting/test_results.md).

The forecasting study was a Deep Learning project at Politecnico di Bari
(exam session 2026_VII). Its pipeline, from the raw files to the analysis, is
drawn in [`pipeline_horizontal.png`](docs/forecasting/figures/pipeline_horizontal.png)
and its periods in [`protocol_timeline.png`](docs/forecasting/figures/protocol_timeline.png).
Its documents:

| Document | Content |
|----------|---------|
| [`protocol.md`](docs/forecasting/protocol.md) | split, forecast origins, horizons, metrics, refit policy, test access |
| [`data_card.md`](docs/forecasting/data_card.md) | panel columns, availability at the origin, external variables |
| [`audit_report.md`](docs/forecasting/audit_report.md) | data audit of the raw files |
| [`decisions.md`](docs/forecasting/decisions.md) | every design decision of the study, with its reason and the alternatives |
| [`ablation_notes.md`](docs/forecasting/ablation_notes.md) | feature ablation A / B / C and one-variable ablation |
| [`test_results.md`](docs/forecasting/test_results.md) | the single test evaluation, per horizon, validation vs test |
| [`analysis_notes.md`](docs/forecasting/analysis_notes.md) | series, slices, holidays, promotions, failures, limitations |
| [`environment.md`](docs/forecasting/environment.md), [`compute_budget.md`](docs/forecasting/compute_budget.md) | hardware, software, compute time (113.6 minutes over 104 runs) |

## Repository layout

```
src/domain/           rules, models without frameworks, ports
src/application/      use cases, forecast service
src/infrastructure/   adapters: files, PyTorch, LightGBM, figures, documents
src/interfaces/       command line, commands, REST API, composition root
configs/              base, features, models, tuning, ablation, test plan, frozen final settings, serving
scripts/reproduce.sh  the whole pipeline
tests/                unit, golden-master and golden-output tests
results/              scores, tables, figures, run registry (results/runs/runs.csv)
models/               scalers (versioned) and trained networks (not versioned)
data/                 raw and processed data (not versioned)
docs/architecture/    architecture, quality scenarios, before/after, step measurements, ADRs, diagrams
docs/forecasting/     the forecasting study: protocol, data, results, decisions
Dockerfile, compose.yaml, requirements-serve.txt   the forecast-service container
```
