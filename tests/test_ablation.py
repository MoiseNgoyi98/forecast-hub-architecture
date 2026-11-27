"""Tests for the feature ablation: variants, block membership, decision rule, runner."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.application.analysis.ablation import (
    DAY_TYPE_SLICE,
    PROMOTION_SLICE,
    ablation_decision,
    ablation_run_name,
    attach_target_slices,
    feature_changes,
    identical_variants,
    mean_over_seeds,
    slice_wape,
)
from src.application.training import run_name_for
from src.domain.features import availability, block_columns, group_features
from src.domain.schema import columns_with
from src.infrastructure.config import load_config, load_feature_config
from src.infrastructure.model_configs import frozen_overrides
from src.infrastructure.paths import ABLATION_DIR, PROJECT_ROOT
from src.interfaces import launch

FEATURE_CONFIG = load_feature_config()
ABLATION = load_config(PROJECT_ROOT / "configs" / "ablation.yaml")
HORIZON = 28
PAST_ONLY = ["oil_price_scaled", "transactions_scaled", "transactions_missing"]
VARIANTS = sorted({v for variants in ABLATION["runs"].values() for v in variants})


CALENDAR = [
    "sales_scaled",
    "sales_lag364",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
    "day_of_month_sin",
    "day_of_month_cos",
    "week_of_year_sin",
    "week_of_year_cos",
    "is_payday",
    "is_closed_calendar",
]
HOLIDAYS = [
    "holiday_national",
    "holiday_local",
    "is_holiday_any",
    "is_event",
    "is_work_day",
]
PROMOTIONS = ["onpromotion_scaled", "promo_recorded"]


# Variants


def test_frozen_groups_are_unchanged() -> None:
    """A, B and C were used for selection and the frozen configs: their lists are fixed."""
    assert group_features("A", FEATURE_CONFIG) == CALENDAR
    assert group_features("B", FEATURE_CONFIG) == CALENDAR + HOLIDAYS + PROMOTIONS
    assert group_features("C", FEATURE_CONFIG) == (
        CALENDAR + HOLIDAYS + PROMOTIONS + PAST_ONLY
    )


def test_every_planned_variant_is_defined() -> None:
    assert set(VARIANTS) <= set(FEATURE_CONFIG["groups"])
    assert len(ABLATION["runs"]["gru"]) == 9
    assert ABLATION["runs"]["lgbm"] == ["A", "B", "C"]


def test_variant_contents() -> None:
    def features(name: str) -> set[str]:
        return set(group_features(name, FEATURE_CONFIG))

    assert features("A_promo") == set(CALENDAR + PROMOTIONS)
    assert features("A_hol") == set(CALENDAR + HOLIDAYS)
    assert features("B_oil") == features("B") | {"oil_price_scaled"}
    assert features("B_trans") == features("B") | {
        "transactions_scaled",
        "transactions_missing",
    }
    assert features("B_no_promo_flag") == features("B") - {"promo_recorded"}
    # is_holiday_any is the union of all scopes, so it goes with the local flag.
    assert features("B_national_hol") == features("B") - {
        "holiday_local",
        "is_holiday_any",
    }
    assert "holiday_national" in features("B_national_hol")


@pytest.mark.parametrize("variant", VARIANTS)
def test_future_block_has_no_past_only_target_or_flag(variant: str) -> None:
    past, future = block_columns(variant, HORIZON, FEATURE_CONFIG)
    forbidden = {"past_only", "target", "flag"}
    assert not {availability(name, FEATURE_CONFIG) for name in future} & forbidden
    assert not set(past) & set(columns_with("flag"))


@pytest.mark.parametrize("variant", VARIANTS)
def test_oil_and_transactions_only_in_the_past_block(variant: str) -> None:
    past, future = block_columns(variant, HORIZON, FEATURE_CONFIG)
    for name in PAST_ONLY:
        assert name not in future
        if name in group_features(variant, FEATURE_CONFIG):
            assert name in past


def test_removing_a_feature_that_is_not_inherited_raises() -> None:
    config = {
        **FEATURE_CONFIG,
        "groups": {
            **FEATURE_CONFIG["groups"],
            "bad": {"extends": "A", "remove": ["x"]},
        },
    }
    with pytest.raises(ValueError, match="does not inherit"):
        group_features("bad", config)


def test_feature_changes_labels() -> None:
    assert feature_changes("A", FEATURE_CONFIG) == "base"
    assert feature_changes("B_oil", FEATURE_CONFIG) == "B + oil_price_scaled"
    assert feature_changes("B_no_promo_flag", FEATURE_CONFIG) == "B - promo_recorded"
    assert (
        feature_changes("B_national_hol", FEATURE_CONFIG)
        == "B - holiday_local - is_holiday_any"
    )


# Decision rule


def test_decision_keeps_b_when_no_variant_passes_the_margin() -> None:
    scores = {"B": [0.110, 0.112, 0.114], "C": [0.108, 0.110, 0.112]}
    # gain 0.002 < 2 x std 0.002 = 0.004
    group, reason = ablation_decision(scores, "B", 2)
    assert group == "B"
    assert "B stays" in reason


def test_decision_adopts_a_variant_beyond_the_margin() -> None:
    scores = {"B": [0.120, 0.121, 0.122], "C": [0.110, 0.111, 0.112]}
    group, _ = ablation_decision(scores, "B", 2)
    assert group == "C"


def test_decision_margin_uses_the_larger_std() -> None:
    # gain 0.005; std of B 0.001, std of C 0.003 -> margin 0.006: B stays.
    scores = {"B": [0.119, 0.120, 0.121], "C": [0.112, 0.115, 0.118]}
    assert ablation_decision(scores, "B", 2)[0] == "B"
    assert ablation_decision(scores, "B", 1)[0] == "C"


def test_decision_picks_the_lowest_mean_among_passing_variants() -> None:
    scores = {
        "B": [0.120, 0.121, 0.122],
        "C": [0.110, 0.111, 0.112],
        "B_oil": [0.105, 0.106, 0.107],
    }
    assert ablation_decision(scores, "B", 2)[0] == "B_oil"


def test_identical_variants_point_to_the_first_equal_variant() -> None:
    scores = {
        "A": [0.11, 0.12, 0.13],
        "B": [0.10, 0.11, 0.12],
        "C": [0.10, 0.11, 0.12],
        "D": [0.10, 0.11, 0.13],
    }
    assert identical_variants(scores) == {"C": "B"}


# Frozen settings and runner


@pytest.mark.parametrize("model", ["gru", "transformer", "lgbm"])
def test_frozen_overrides_rebuild_the_final_config(model: str) -> None:
    overrides = frozen_overrides(model)
    frozen = load_config(PROJECT_ROOT / "configs" / "final" / f"{model}.yaml")
    assert overrides == frozen["selection"]["overrides"]


def test_frozen_overrides_detect_an_edited_final_config(tmp_path: Path) -> None:
    frozen = load_config(PROJECT_ROOT / "configs" / "final" / "gru.yaml")
    frozen["model"]["dropout"] = 0.5
    (tmp_path / "gru.yaml").write_text(yaml.safe_dump(frozen))
    with pytest.raises(ValueError, match="does not match"):
        frozen_overrides("gru", final_dir=tmp_path)


def test_ablation_run_names_never_reuse_stability_run_names() -> None:
    name = ablation_run_name("gru", "B", 42)
    assert name != run_name_for("gru", "B", 42)
    assert name == "gru_B_ablation_seed42"


def test_launch_run_uses_one_official_process_per_run(monkeypatch) -> None:
    commands = []

    def fake_run(command, cwd, check):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(launch.subprocess, "run", fake_run)
    launch.launch_run(
        "gru",
        "B_oil",
        123,
        "gru_B_oil_ablation_seed123",
        {"model.hidden_size": 32},
        ABLATION_DIR,
    )
    (command,) = commands
    assert "--official" in command
    assert command[command.index("--group") + 1] == "B_oil"
    assert command[command.index("--seed") + 1] == "123"
    assert command[command.index("--results-dir") + 1] == "results/ablation"
    assert command[command.index("--set") + 1] == "model.hidden_size=32"


# Slices


def _predictions() -> pd.DataFrame:
    """Two target days of one series, h = 7, with known errors."""
    return pd.DataFrame(
        {
            "origin_date": pd.to_datetime(["2016-05-01", "2016-05-02", "2016-05-03"]),
            "store_nbr": [1, 1, 1],
            "family": ["DELI", "DELI", "DELI"],
            "h": [7, 7, 7],
            "target_date": pd.to_datetime(["2016-05-08", "2016-05-09", "2016-05-10"]),
            "y_true": [100.0, 50.0, 0.0],
            "y_pred": [90.0, 60.0, 5.0],
            "model": "gru",
            "mask": [1, 1, 0],
        }
    )


def _panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2016-05-08", "2016-05-09", "2016-05-10"]),
            "store_nbr": [1, 1, 1],
            "family": ["DELI", "DELI", "DELI"],
            "onpromotion": [3, 0, 0],
            "is_holiday_any": [0, 0, 1],
            "is_event": [0, 1, 0],
        }
    )


def test_target_slices_describe_the_target_day() -> None:
    sliced = attach_target_slices(_predictions(), _panel())
    assert sliced[PROMOTION_SLICE].tolist() == [
        "promotion",
        "no promotion",
        "no promotion",
    ]
    assert sliced[DAY_TYPE_SLICE].tolist() == [
        "other day",
        "holiday or event",
        "holiday or event",
    ]


def test_missing_panel_row_raises() -> None:
    with pytest.raises(ValueError, match="no panel row"):
        attach_target_slices(_predictions(), _panel().iloc[:2])


def test_slice_wape_scores_only_open_days_and_flags_zero_denominators() -> None:
    sliced = attach_target_slices(_predictions(), _panel())
    table = slice_wape(sliced, DAY_TYPE_SLICE, [7]).set_index(DAY_TYPE_SLICE)
    assert table.loc["other day", "wape"] == pytest.approx(10 / 100)
    # 2016-05-09: |50 - 60| / 50; 2016-05-10 is masked (closed) and not scored.
    assert table.loc["holiday or event", "wape"] == pytest.approx(10 / 50)
    assert table.loc["holiday or event", "n_scored"] == 1

    zero = sliced.assign(y_true=0.0)
    undefined = slice_wape(zero, PROMOTION_SLICE, [7])
    assert undefined["wape"].isna().all()


def test_mean_over_seeds_keeps_undefined_slices_undefined() -> None:
    first = pd.DataFrame(
        {"h": [7, 7], "slice": ["a", "b"], "n_scored": [5, 0], "wape": [0.1, np.nan]}
    )
    second = first.assign(wape=[0.3, np.nan])
    stats = mean_over_seeds([first, second], ["h", "slice"]).set_index("slice")
    assert stats.loc["a", "wape_mean"] == pytest.approx(0.2)
    assert stats.loc["a", "wape_min"] == pytest.approx(0.1)
    assert stats.loc["a", "n_seeds"] == 2
    assert np.isnan(stats.loc["b", "wape_mean"])
