# Retail Forecasting — Corporación Favorita

Deep Learning project, Politecnico di Bari (exam session 2026_VII).

## Objective

Forecast daily sales per **store × product family** in the Kaggle
[Store Sales — Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
(Corporación Favorita) dataset, 7, 14 and 28 days ahead. We compare a
seasonal-naive baseline with deep-learning models written and trained from
scratch in PyTorch.

Split (chronological): train 2013-01-01 → 2016-03-31, validation
2016-04-01 → 2016-12-31, test 2017-01-01 → 2017-08-15 (locked).

## Pipeline overview

Each stage names the script or file that implements it. The test period is
kept apart and joins the pipeline only at the single test evaluation, after
every setting has been frozen. Diamonds mark the two decision points, both
taken on validation scores only. The Mermaid sources are in
`docs/figures/*.mmd`.

```mermaid
flowchart TD
    raw["Raw Kaggle CSV files<br/>data/raw"] --> audit["Data audit<br/>run_audit.py"]
    audit --> subset["Subset: 10 stores x 5 families, chosen on train only<br/>select_subset.py"]
    subset --> panel["Clean daily panel and schema<br/>build_panel.py"]
    panel --> split["Chronological split: train / validation / test locked<br/>split.py"]
    split --> feats["Features and windows, scalers fitted on train<br/>build_features.py"]
    feats --> models["Models: 3 seasonal-naive baselines, GRU,<br/>compact Transformer, LightGBM"]
    models --> harness["Rolling-origin harness, h = 7, 14, 28 days<br/>backtest.py"]
    harness --> val["Validation: fair tuning and 3 seeds<br/>run_grid.py, run_seeds.py"]
    val --> select{"Model selection<br/>validation scores only"}
    select --> ablation["Feature ablation A / B / C<br/>run_ablation.py"]
    ablation --> rule{"Ablation rule<br/>feature group per model"}
    rule --> freeze["Freeze: configs/final<br/>git tag pre-test-freeze"]
    freeze --> testeval["Refit on train + validation,<br/>single test evaluation<br/>evaluate_test.py"]
    locked[("Test period 2017-01-01 to 2017-08-15<br/>locked until this step")] -.->|"opened once"| testeval
    testeval --> analysis["Analysis and report<br/>run_analysis.py"]

    classDef decision fill:#fff4d6,stroke:#b8860b,color:#222
    classDef lockedNode fill:#fde2e2,stroke:#b22222,color:#222,stroke-width:2px
    class select,rule decision
    class locked lockedNode
```

![Pipeline overview](docs/figures/pipeline.png)

*Figure 1. Pipeline from the raw CSV files to the analysis; the test period is opened once.*

### Protocol timeline

The modelled data start on 2013-01-02 because January 1 is a closed day
(`docs/decisions.md`, D3-D4). Every origin is a day; its 28 target days stay
inside the evaluated period.

```mermaid
flowchart LR
    train["Train<br/>2013-01-02 to 2016-03-31<br/>fit models, scalers, encoders"] --> val["Validation<br/>2016-04-01 to 2016-12-31<br/>248 daily origins"]
    val --> test["Test, locked<br/>2017-01-01 to 2017-08-15<br/>200 daily origins"]

    classDef trainNode fill:#dbe9f6,stroke:#2b5d8a,color:#222
    classDef valNode fill:#fff4d6,stroke:#b8860b,color:#222
    classDef lockedNode fill:#fde2e2,stroke:#b22222,color:#222,stroke-width:2px
    class train trainNode
    class val valNode
    class test lockedNode
```

![Protocol timeline](docs/figures/protocol_timeline.png)

*Figure 2. Chronological train / validation / test periods and the number of daily forecast origins.*

## Installation

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
pytest -q
```

## Data

The dataset is not versioned (`data/raw/*` is git-ignored).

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

`data/raw/` then contains 7 CSV files. We use `train.csv`, `stores.csv`,
`oil.csv`, `holidays_events.csv` and `transactions.csv`.
**`test.csv` and `sample_submission.csv` are never used:** they belong to the
Kaggle submission and have no sales labels. Our test set is the last period of
`train.csv` (2017-01-01 → 2017-08-15).

## Structure

```
configs/          YAML configurations (base.yaml, features.yaml, models/, final/, test.yaml)
data/raw/         original Kaggle CSV files (not versioned)
data/processed/   processed datasets (not versioned)
src/              source code: data, features, models, train, eval, analysis, utils
scripts/          reproduce.sh, and one wrapper per command of the command-line interface
Dockerfile        container of the forecast service (compose.yaml mounts data and models)
tests/            pytest tests
results/          metrics, predictions, figures, run registry (results/runs/runs.csv)
models/           fitted scalers and checkpoints (*.pt not versioned)
docs/             protocol, data card, decision log and result notes
docs/figures/     pipeline and protocol diagrams (Mermaid sources and PNG)
report/           written report
```

## Results

Test period 2017-01-01 → 2017-08-15 (200 daily origins), evaluated once after every setting was frozen. WAPE = total absolute error / total actual sales over the scored rows (lower is better); learned models: mean ± std over 3 seeds, refitted on train + validation. Gain = relative WAPE reduction against `naive_lag7` (seasonal-naive: the last observed value of the same weekday).

| model | seeds | WAPE h = 7 | WAPE h = 14 | WAPE h = 28 | gain vs naive_lag7, h = 7 | gain vs naive_lag7, h = 14 | gain vs naive_lag7, h = 28 |
|---|---|---:|---:|---:|---:|---:|---:|
| `naive_lag7` | 1 | 0.1790 | 0.1769 | 0.1551 | reference | reference | reference |
| `naive_mean4w` | 1 | 0.1501 | 0.1476 | 0.1521 | +16.1% | +16.6% | +1.9% |
| `gru_B` | 3 | 0.1151 ± 0.0051 | 0.1169 ± 0.0054 | 0.1168 ± 0.0045 | +35.7% | +33.9% | +24.7% |
| `transformer_B` | 3 | 0.1172 ± 0.0023 | 0.1181 ± 0.0022 | 0.1171 ± 0.0023 | +34.5% | +33.3% | +24.5% |
| `lgbm_B` | 3 | 0.1197 ± 0.0004 | 0.1199 ± 0.0005 | 0.1191 ± 0.0008 | +33.1% | +32.2% | +23.2% |

Main deep learning model: **gru**, chosen on the validation period before the test period was opened, with the pre-registered rule: mean score gru 0.1138 (std 0.0017), transformer 0.1128 (std 0.0009); gap 0.0011, larger std 0.0017: gap smaller than the seed spread, so gru (simpler) is kept.

Source: `results/test/test_summary.csv` (MAE, RMSE, MASE and the other baselines are there too); details in `docs/test_results.md`.

## Reproduction

`scripts/reproduce.sh` runs the whole pipeline in order: data check, audit,
subset, panel, features, baselines, tuning grid, seeds, model comparison,
ablation, test evaluation, analysis and environment report. Every step can be
skipped (`--skip grid,seeds`) or run alone (`--only analysis`); `--list`
prints the steps.

```bash
source .venv/bin/activate
bash scripts/reproduce.sh                   # every step except the test evaluation
```

The test evaluation is locked: it runs only with `--unlock-test`, on the
commit tagged `pre-test-freeze`, and refuses to run a second time once test
results exist (`docs/protocol.md`). Without the flag, the stored results in
`results/test/` are used.

### Command-line interface

Every step is a command of one interface; `scripts/reproduce.sh` calls them in
order, and each script of `scripts/` runs its command with the same options.

```bash
python -m src.interfaces.cli --list              # the commands
python -m src.interfaces.cli train --help        # options of one command
python -m src.interfaces.cli train --model gru --group B
python -m src.interfaces.cli compare --runs naive_lag364 gru_B lgbm_B
```

| step | command | script |
|---|---|---|
| audit | `audit` | `run_audit.py` |
| subset | `select-subset` | `select_subset.py` |
| panel | `build-panel` | `build_panel.py` |
| features | `build-features` | `build_features.py` |
| baselines | `baseline [--official]` | `run_baseline.py` |
| one training run | `train --model ... [--group] [--set] [--seed] [--official]` | `train.py` |
| tuning grid | `grid [--models] [--resume]` | `run_grid.py` |
| seeds | `seeds [--resume]` | `run_seeds.py` |
| comparison | `compare [--runs]` | `compare_models.py` |
| ablation | `ablation [--models] [--resume] [--runs-only \| --summary-only]` | `run_ablation.py` (`--runs-only`), `analyze_ablation.py` (`--summary-only`) |
| test evaluation | `evaluate-test --unlock-test [--resume]` | `evaluate_test.py` |
| test summary | `summarize-test` | `summarize_test.py` |
| analysis | `analysis` | `run_analysis.py` |
| environment | `report-env` | `report_env.py` |

### Forecast service, REST API and container

The stored final models answer forecast requests for one series, one model
and one origin up to the validation end (2016-12-31): forecasts only, no
training, no scoring, no sales after the validation end
(`docs/architecture/04_api.md`).

```bash
python -m src.interfaces.cli forecast --store 44 --family "GROCERY I" --origin 2016-12-31
python -m src.interfaces.cli serve       # REST API on http://127.0.0.1:8000, docs at /docs
curl -X POST http://127.0.0.1:8000/forecast -H "content-type: application/json" \
  -d '{"store_nbr": 44, "family": "GROCERY I", "model": "gru_B", "origin": "2016-12-31"}'
```

Endpoints: `GET /health`, `GET /models` (LightGBM is listed but not served:
no saved model), `GET /series`, `POST /forecast`. The container holds the
code only; the panel and the models are mounted read-only:

```bash
docker build -t forecast-hub-api .
docker run --rm -p 8000:8000 \
  -v "$PWD/data/processed:/app/data/processed:ro" \
  -v "$PWD/models:/app/models:ro" \
  forecast-hub-api                       # or: docker compose up --build
```

Compute time of every reported run (training, inference and scoring) is in
`docs/compute_budget.md`: 113.6 minutes (1.89 hours) over 104 runs. Hardware
and software are in `docs/environment.md`: Apple M5, 16 GB RAM, macOS 26.5.1,
Python 3.11.17, training devices CPU and MPS (Apple GPU through PyTorch). Seeds: 42 for
single runs, 42, 123 and 2026 for the stability runs; all settings are in
`configs/`.

## Documentation

| file | content |
|---|---|
| [`docs/protocol.md`](docs/protocol.md) | split, forecast origins, horizons, metrics, refit policy, test access |
| [`docs/data_card.md`](docs/data_card.md) | panel columns, availability at the origin, external and auxiliary variables |
| [`docs/audit_report.md`](docs/audit_report.md) | data audit of the raw files |
| [`docs/decisions.md`](docs/decisions.md) | every design decision with its reason and the alternatives |
| [`docs/ablation_notes.md`](docs/ablation_notes.md) | feature ablation A / B / C and one-variable ablation |
| [`docs/test_results.md`](docs/test_results.md) | single test evaluation: tables per horizon, validation vs test |
| [`docs/analysis_notes.md`](docs/analysis_notes.md) | model analysis: series, slices, holidays, promotions, failures, limitations |
| [`docs/environment.md`](docs/environment.md), [`docs/compute_budget.md`](docs/compute_budget.md) | hardware, software and compute time |
