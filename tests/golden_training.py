"""Training golden master: networks trained on the synthetic panel, recorded once.

The golden master of tests/golden_master.py restores trained networks and
never trains one. This one trains tiny networks on the CPU through
``NeuralForecaster.fit``, so any change of the training path (loop, early
stopping, scheduler, checkpoint and log files, fit skeleton) that moves a
weight, an epoch or a forecast is caught. It also checks panel building:
``build_panel`` on the synthetic raw frames of tests/test_clean.py against a
fixture, and on the real raw files of data/raw/ against the stored panel
(data/ is not under version control, so that check needs a local copy).

Rebuild only when a change of training is intended:

    python -m tests.golden_training write [--overwrite]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from src.domain import cleaning
from src.domain.evaluation import fit_columns
from src.domain.periods import evaluation_origins, get_periods
from src.infrastructure.config import load_config
from src.infrastructure.panel_store import load_panel, panel_path
from src.infrastructure.paths import BASE_CONFIG_PATH, PROJECT_ROOT
from src.infrastructure.raw_data import load_raw, raw_dir_from_config
from src.infrastructure.torch.neural import NeuralForecaster
from tests.feature_fixtures import FEATURE_CONFIG, make_feature_panel
from tests.golden_master import forecast_at_origins
from tests.synthetic import SYNTHETIC_CONFIG
from tests.test_clean import FAMILIES, PANEL_CONFIG, STORES, make_raw

GOLDEN_DIR = Path(__file__).parent / "golden"
HISTORY_FILE = GOLDEN_DIR / "training_history.parquet"
FORECASTS_FILE = GOLDEN_DIR / "training_forecasts.parquet"
SUMMARY_FILE = GOLDEN_DIR / "training_summary.json"
PANEL_FILE = GOLDEN_DIR / "panel_build.parquet"
CLOSURE_MIN_DAYS = 15
SUBSET_CONFIG_PATH = PROJECT_ROOT / "configs" / "subset.yaml"
RAW_FILES = ("train", "stores", "oil", "holidays_events", "transactions")

GROUP = "B"
# Wall-clock seconds are left out: they are the only non-deterministic column.
HISTORY_COLUMNS = ["epoch", "train_loss", "val_wape", "lr"]
# Patience and the plateau scheduler are short so that the early-stopping run
# both lowers the learning rate and stops before max_epochs.
TRAINING = {
    "batch_size": 64,
    "learning_rate": 1.0e-2,
    "weight_decay": 0.0,
    "max_epochs": 12,
    "patience": 3,
    "min_delta": 0.0,
    "grad_clip_norm": 1.0,
    "lr_scheduler": {"enabled": True, "factor": 0.5, "patience": 1},
    "force_cpu": True,
}
REFIT_EPOCHS = 3
MODELS = {
    "gru": {
        "name": "gru",
        "hidden_size": 16,
        "num_layers": 1,
        "dropout": 0.0,
        "embedding_dim": 4,
        "decoder_hidden": 16,
    },
    "transformer": {
        "name": "transformer",
        "d_model": 16,
        "num_heads": 2,
        "num_layers": 1,
        "feedforward_dim": 32,
        "dropout": 0.0,
        "embedding_dim": 4,
        "decoder_hidden": 16,
    },
}
# (network, early stopping on the validation origins or fixed-length refit)
SCENARIOS = {
    "gru_early_stopping": ("gru", True),
    "transformer_early_stopping": ("transformer", True),
    "gru_refit": ("gru", False),
    "transformer_refit": ("transformer", False),
}


def weights_sha256(state: dict[str, torch.Tensor]) -> str:
    """Fingerprint of a state dict: parameter names, shapes and exact values."""
    digest = hashlib.sha256()
    for name, tensor in state.items():
        values = tensor.detach().cpu().contiguous()
        digest.update(f"{name}:{tuple(values.shape)}:{values.dtype}".encode())
        digest.update(values.numpy().tobytes())
    return digest.hexdigest()


def synthetic_panel() -> pd.DataFrame:
    """The synthetic panel up to the validation end (the test lock stays closed)."""
    panel = make_feature_panel()
    val_end = get_periods(SYNTHETIC_CONFIG)["val"][1]
    return panel.loc[panel["date"] <= val_end].reset_index(drop=True)


def train_scenario(scenario: str, workdir: Path) -> dict[str, Any]:
    """Fit one network as the harness would and collect what the golden master compares."""
    network, early_stopping = SCENARIOS[scenario]
    training = TRAINING if early_stopping else {**TRAINING, "max_epochs": REFIT_EPOCHS}
    panel = synthetic_panel()
    forecaster = NeuralForecaster(
        {"model": MODELS[network], "training": training},
        FEATURE_CONFIG,
        GROUP,
        scenario,
        validation_panel=panel if early_stopping else None,
        models_dir=workdir / "models",
        results_dir=workdir / "results",
    )
    fit_until = "train" if early_stopping else "val"
    fit_end = get_periods(SYNTHETIC_CONFIG)[fit_until][1]
    fit_rows = panel.loc[panel["date"] <= fit_end, fit_columns()]
    forecaster.fit(fit_rows.reset_index(drop=True), SYNTHETIC_CONFIG)

    checkpoint = torch.load(
        workdir / "models" / scenario / "best.pt", map_location="cpu", weights_only=True
    )
    forecasts = forecast_at_origins(
        forecaster, panel, evaluation_origins("val", SYNTHETIC_CONFIG), SYNTHETIC_CONFIG
    )
    history = forecaster.training.history[HISTORY_COLUMNS]
    return {
        "history": history.assign(scenario=scenario),
        "forecasts": forecasts.assign(scenario=scenario),
        "summary": {
            "best_epoch": int(forecaster.training.best_epoch),
            "epochs": len(history),
            "n_parameters": int(forecaster.training.n_parameters),
            "weights_sha256": weights_sha256(forecaster.network.state_dict()),
            "checkpoint_sha256": weights_sha256(checkpoint),
            "files": sorted(
                str(path.relative_to(workdir))
                for path in workdir.rglob("*")
                if path.is_file()
            ),
        },
    }


def build_synthetic_panel() -> pd.DataFrame:
    return cleaning.build_panel(
        make_raw(), STORES, FAMILIES, PANEL_CONFIG, closure_min_days=CLOSURE_MIN_DAYS
    )


def real_panel_inputs_exist() -> bool:
    """True when the raw Kaggle files and the stored panel are both available."""
    raw_dir = raw_dir_from_config()
    raw_files = all((raw_dir / f"{name}.csv").exists() for name in RAW_FILES)
    return raw_files and panel_path(load_config(BASE_CONFIG_PATH)).exists()


def build_real_panel() -> pd.DataFrame:
    """The panel rebuilt from data/raw/ with the settings the build-panel command uses."""
    config = load_config(BASE_CONFIG_PATH)
    subset = load_config(SUBSET_CONFIG_PATH)
    return cleaning.build_panel(
        {name: load_raw(name) for name in RAW_FILES},
        subset["stores"],
        subset["families"],
        config["panel"],
        config["audit"]["closure_min_days"],
    )


def stored_panel() -> pd.DataFrame:
    """data/processed/panel.parquet with every date.

    Building the panel reads every date by design, so the comparison opens the
    test lock in memory, through the single reader of the panel file.
    """
    return load_panel({**load_config(BASE_CONFIG_PATH), "allow_test": True})


def write_fixtures(overwrite: bool) -> None:
    files = (HISTORY_FILE, FORECASTS_FILE, SUMMARY_FILE, PANEL_FILE)
    existing = [path for path in files if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{existing[0]} exists; pass --overwrite to replace it.")
    histories, forecasts, summaries = [], [], {}
    for scenario in SCENARIOS:
        with tempfile.TemporaryDirectory() as tmp:
            run = train_scenario(scenario, Path(tmp))
        histories.append(run["history"])
        forecasts.append(run["forecasts"])
        summaries[scenario] = run["summary"]
        print(scenario, json.dumps(run["summary"]))
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    pd.concat(histories, ignore_index=True).to_parquet(HISTORY_FILE, index=False)
    pd.concat(forecasts, ignore_index=True).to_parquet(FORECASTS_FILE, index=False)
    SUMMARY_FILE.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    build_synthetic_panel().to_parquet(PANEL_FILE, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("write", help="rebuild the training fixtures")
    write.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    write_fixtures(args.overwrite)


if __name__ == "__main__":
    main()
