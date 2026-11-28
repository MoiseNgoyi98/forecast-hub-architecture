"""Model analysis on the stored forecasts (test period, plus validation for two open questions).

Reads forecasts only, through the result ports (test refits, validation seed
runs, ablation runs), and the panel covariates of their target days; no model
is fitted or run. A learned model's forecast is the mean of its seed
forecasts. Settings: configs/analysis.yaml. Every table and figure goes
through the :class:`AnalysisOutputs` port:

- actual vs predicted for four representative series, and a forecast fan;
- WAPE and bias by family, store and target weekday;
- holiday / event days and promotion days; group A vs group B of the GRU;
- the largest errors of the main model, residual autocorrelation and the
  residual calendar profile;
- the 52-week naive forecast on validation vs test, and the validation
  error profile over horizons.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.application.analysis.ablation import (
    DAY_TYPE_SLICE,
    PROMOTION_SLICE,
    ablation_run_name,
    attach_target_slices,
)
from src.application.analysis.diagnostics import (
    acf_bound,
    classify_errors,
    error_table,
    example_cases,
    holiday_episodes,
    largest_errors,
    promotion_shares,
    representative_series,
    residual_acf,
    seed_mean_forecast,
    spaced_origins,
    with_reference_flag,
)
from src.application.analysis.holdout import mark_undefined
from src.domain.periods import get_periods
from src.domain.ports import AnalysisOutputs, ResultStore

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
LAST_DAY = "last"
RATIO_COLUMNS = ["wape", "bias"]
EARTHQUAKE_FLAG = "earthquake_period"
PAYDAY_FLAG = "is_payday"
FEATURE_GROUPS = {"A", "B", "C"}


class Analysis:
    """Settings, forecast readers and outputs of one analysis run.

    Args:
        config: The base configuration (periods, seeds, horizons).
        settings: configs/analysis.yaml.
        test_results: The test results (refit and baseline forecasts, test summary).
        val_results: The main results (validation forecasts of the seed runs).
        ablation_results: The ablation results (validation forecasts by variant).
        outputs: Where the tables and figures go.
    """

    def __init__(
        self,
        config: dict[str, Any],
        settings: dict[str, Any],
        test_results: ResultStore,
        val_results: ResultStore,
        ablation_results: ResultStore,
        outputs: AnalysisOutputs,
    ) -> None:
        self.config = config
        self.settings = settings
        self.seeds = config["stability_seeds"]
        self.horizons = config["horizons"]
        self.test_results = test_results
        self.val_results = val_results
        self.ablation_results = ablation_results
        self.outputs = outputs

    def save(self, table: pd.DataFrame, name: str) -> None:
        """Store a table, with a NaN ratio (zero denominator) written as "undefined"."""
        ratios = [column for column in table.columns if column in RATIO_COLUMNS]
        self.outputs.save_table(mark_undefined(table, ratios), name)

    def test_forecast(self, label: str) -> pd.DataFrame:
        """Seed-mean test forecast of ``label`` (``{model}_{group}``) or a baseline's forecast."""
        if label.rpartition("_")[2] not in FEATURE_GROUPS:
            return self.test_results.predictions(label, "test").assign(model=label)
        runs = [
            self.test_results.predictions(f"{label}_refit_seed{seed}", "test")
            for seed in self.seeds
        ]
        return seed_mean_forecast(runs, label)

    def val_forecast(self, label: str, ablation: bool = False) -> pd.DataFrame:
        """Seed-mean validation forecast: stability runs, ablation runs, or a baseline's single run."""
        model, _, group = label.rpartition("_")
        # A learned label ends in its feature group; the single earlier run of a
        # learned model (e.g. gru_B_val.csv) is never used, only its seed runs.
        if group not in FEATURE_GROUPS:
            return self.val_results.predictions(label, "val").assign(model=label)
        if ablation:
            runs = [
                self.ablation_results.predictions(
                    ablation_run_name(model, group, seed), "val"
                )
                for seed in self.seeds
            ]
        else:
            runs = [
                self.val_results.predictions(f"{label}_seed{seed}", "val")
                for seed in self.seeds
            ]
        return seed_mean_forecast(runs, label)


def family_slug(family: str) -> str:
    """Family name usable in a file name."""
    return family.replace("/", "_").replace(" ", "_")


def series_rows(
    table: pd.DataFrame, store: int, family: str, date_column: str = "date"
) -> pd.DataFrame:
    """Rows of one series, sorted by date."""
    return table.loc[
        (table["store_nbr"] == store) & (table["family"] == family)
    ].sort_values(date_column)


def pivot(
    table: pd.DataFrame, index: str, columns: str, values: str, column_order: list[str]
) -> pd.DataFrame:
    """Pivot with the columns in a fixed order."""
    return table.pivot(index=index, columns=columns, values=values)[column_order]


def overall_table(analysis: Analysis, forecasts: pd.DataFrame) -> pd.DataFrame:
    """WAPE and bias of the seed-mean forecast next to the mean of the per-seed WAPE."""
    table = error_table(
        forecasts.loc[forecasts["h"].isin(analysis.horizons)], ["model", "h"]
    )
    summary = analysis.test_results.summary_table("test_summary")[
        ["model", "h", "wape_mean"]
    ]
    summary = summary.rename(columns={"wape_mean": "mean_of_seed_wape"})
    return table.merge(summary, on=["model", "h"], how="left")


def representative_figures(
    analysis: Analysis, panel: pd.DataFrame, forecasts: pd.DataFrame
) -> pd.DataFrame:
    """Actual vs predicted at h = 7, 14, 28 days for four series chosen on the train period."""
    periods = get_periods(analysis.config)
    train = panel.loc[panel["date"].between(*periods["train"])]
    chosen = representative_series(train, analysis.settings["representative"]["roles"])
    test_rows = panel.loc[panel["date"].between(*periods["test"])]
    models = [m for m in analysis.settings["models"] if m != "naive_lag7"]
    for _, series in chosen.iterrows():
        store, family = series["store_nbr"], series["family"]
        analysis.outputs.series_by_horizon(
            series_rows(test_rows, store, family),
            series_rows(forecasts, store, family, "target_date"),
            models,
            analysis.horizons,
            f"Store {store} {family} ({series['role'].replace('_', ' ')}): actual vs forecast, test period",
            f"actual_vs_pred_{store}_{family_slug(family)}",
        )
    return chosen


def fan_figure(
    analysis: Analysis,
    panel: pd.DataFrame,
    forecasts: pd.DataFrame,
    chosen: pd.DataFrame,
) -> list:
    """Full 28-day forecast paths of the highest-volume series from evenly spaced origins."""
    settings = analysis.settings["fan"]
    series = chosen.set_index("role").loc["highest_volume"]
    store, family = series["store_nbr"], series["family"]
    rows = series_rows(forecasts, store, family, "target_date")
    origins = spaced_origins(rows["origin_date"], settings["n_origins"])
    models = [
        analysis.settings["main_model"],
        "transformer_B",
        "lgbm_B",
        "naive_mean4w",
    ]
    analysis.outputs.fan(
        series_rows(panel, store, family),
        {origin: rows.loc[rows["origin_date"] == origin] for origin in origins},
        models,
        settings["history_days"],
        f"Store {store} {family}: 28-day forecast paths from three test origins",
        "fan",
    )
    return origins


def slice_comparisons(
    analysis: Analysis, panel: pd.DataFrame, forecasts: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """WAPE and bias by family, store and target weekday (h = 7, 14, 28 days)."""
    models = analysis.settings["models"]
    official = forecasts.loc[forecasts["h"].isin(analysis.horizons)].copy()
    official["weekday"] = official["target_date"].dt.day_of_week
    stores = (
        panel[["store_nbr", "city", "type"]]
        .drop_duplicates()
        .astype({"city": str, "type": str})
    )

    by_family = error_table(official, ["model", "family", "h"])
    by_store = error_table(official, ["model", "store_nbr", "h"]).merge(
        stores, on="store_nbr"
    )
    by_store["store"] = by_store.apply(
        lambda r: f"{r['store_nbr']} {r['city']} ({r['type']})", axis=1
    )
    # Heatmap rows in store-number order (a text sort would put 11 before 3).
    by_store = by_store.sort_values(["store_nbr", "model", "h"])
    store_order = list(dict.fromkeys(by_store["store"]))
    by_weekday = error_table(official, ["model", "h", "weekday"])
    by_weekday["weekday_name"] = by_weekday["weekday"].map(dict(enumerate(WEEKDAYS)))
    analysis.save(by_family, "errors_by_family_test")
    analysis.save(by_store, "errors_by_store_test")
    analysis.save(by_weekday, "errors_by_weekday_test")

    for name, table, row, order in (
        ("family", by_family, "family", sorted(by_family["family"].unique())),
        ("store", by_store, "store", store_order),
    ):
        analysis.outputs.heatmaps(
            {
                f"h = {h} days": pivot(
                    table.loc[table["h"] == h], row, "model", "wape", models
                ).reindex(order)
                for h in analysis.horizons
            },
            f"Test WAPE by {name} and model (forecast = mean over seeds)",
            "WAPE (total abs. error / total sales)",
            f"wape_heatmap_{name}",
        )
    analysis.outputs.grouped_bars(
        {
            f"h = {h} days": pivot(
                by_weekday.loc[by_weekday["h"] == h],
                "weekday_name",
                "model",
                "wape",
                models,
            ).reindex(WEEKDAYS)
            for h in analysis.horizons
        },
        "Test WAPE by weekday of the target day",
        "Weekday of the target day",
        "WAPE (total abs. error / total sales)",
        "wape_by_weekday",
    )
    analysis.outputs.grouped_bars(
        {
            f"By family, h = {h} days": pivot(
                by_family.loc[by_family["h"] == h], "family", "model", "bias", models
            )
            for h in analysis.settings["slice_horizons"]
        }
        | {
            f"By store, h = {h} days": pivot(
                by_store.loc[by_store["h"] == h], "store_nbr", "model", "bias", models
            )
            for h in analysis.settings["slice_horizons"]
        },
        "Test bias = sum(forecast - actual) / sum(actual); > 0 over-forecast, < 0 under-forecast",
        "Family / store number",
        "Bias (share of actual sales)",
        "bias_by_family_store",
    )
    return {"family": by_family, "store": by_store, "weekday": by_weekday}


def holiday_analysis(
    analysis: Analysis, panel: pd.DataFrame, sliced: pd.DataFrame
) -> pd.DataFrame:
    """Holiday / event days vs other days, and the subset total around each national episode."""
    horizons = analysis.settings["slice_horizons"]
    in_horizons = sliced.loc[sliced["h"].isin(horizons)]
    day_types = error_table(in_horizons, ["model", "h", DAY_TYPE_SLICE])
    analysis.save(day_types, "errors_by_day_type_test")

    test_panel = panel.loc[panel["date"].between(*get_periods(analysis.config)["test"])]
    targets = set(in_horizons["target_date"])
    # An episode that is no target day at any slice horizon has nothing to show.
    episodes = [
        (start, end)
        for start, end in holiday_episodes(test_panel)
        if any(day in targets for day in pd.date_range(start, end))
    ]
    gru_models = [analysis.settings["main_model"], analysis.settings["history_model"]]
    scored = in_horizons.loc[
        (in_horizons["mask"] == 1) & in_horizons["model"].isin(gru_models)
    ]
    totals = scored.groupby(["model", "h", "target_date"], as_index=False)[
        ["y_true", "y_pred"]
    ].sum()
    analysis.outputs.holiday_windows(
        totals,
        episodes,
        gru_models,
        horizons,
        analysis.settings["holidays"]["window_days"],
        "National holidays and events of the test period: total sales of the 50 series, actual vs forecast",
        "holidays",
    )
    rows = []
    for start, end in episodes:
        on_episode = in_horizons.loc[in_horizons["target_date"].between(start, end)]
        table = error_table(on_episode, ["model", "h"])
        rows.append(table.assign(episode_start=start.date(), episode_end=end.date()))
    by_episode = pd.concat(rows, ignore_index=True)
    analysis.save(by_episode, "errors_by_holiday_episode_test")
    return day_types


def promotion_analysis(
    analysis: Analysis, panel: pd.DataFrame, sliced: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Promotion shares per period, test errors on promotion days, group A vs B on validation and test."""
    horizons = analysis.settings["slice_horizons"]
    shares = promotion_shares(panel, get_periods(analysis.config))
    analysis.save(shares, "promotion_share_by_period")

    in_horizons = sliced.loc[sliced["h"].isin(horizons)]
    by_promotion = error_table(in_horizons, ["model", "h", PROMOTION_SLICE])
    analysis.save(by_promotion, "errors_by_promotion_test")

    gru_models = [analysis.settings["history_model"], analysis.settings["main_model"]]
    validation = pd.concat(
        [analysis.val_forecast(label, ablation=True) for label in gru_models],
        ignore_index=True,
    )
    validation = attach_target_slices(
        validation.loc[validation["h"].isin(horizons)], panel
    )
    groups = []
    for period, table in (
        ("val", validation),
        ("test", in_horizons.loc[in_horizons["model"].isin(gru_models)]),
    ):
        for slice_column in (PROMOTION_SLICE, DAY_TYPE_SLICE):
            slices = error_table(table, ["model", "h", slice_column]).rename(
                columns={slice_column: "slice_value"}
            )
            groups.append(slices.assign(period=period, slice=slice_column))
        groups.append(
            error_table(table, ["model", "h"]).assign(
                period=period, slice="all", slice_value="all days"
            )
        )
    a_vs_b = pd.concat(groups, ignore_index=True)
    analysis.save(a_vs_b, "history_vs_group_b_slices")

    panels = {}
    for h in horizons:
        promo = by_promotion.loc[by_promotion["h"] == h]
        panels[f"Test, all models, h = {h} days"] = pivot(
            promo, PROMOTION_SLICE, "model", "wape", analysis.settings["models"]
        )
    for h in horizons:
        rows = a_vs_b.loc[
            (a_vs_b["h"] == h) & (a_vs_b["slice"] != DAY_TYPE_SLICE)
        ].copy()
        rows["case"] = rows["period"] + ": " + rows["slice_value"]
        order = [
            f"{p}: {v}"
            for p in ("val", "test")
            for v in ("all days", "promotion", "no promotion")
        ]
        panels[f"GRU group A vs B, validation and test, h = {h} days"] = pivot(
            rows, "case", "model", "wape", gru_models
        ).reindex(order)
    analysis.outputs.grouped_bars(
        panels,
        "WAPE on target days with and without a promotion (forecast = mean over seeds)",
        "Target-day slice",
        "WAPE (total abs. error / total sales)",
        "promotions",
    )
    return {"shares": shares, "by_promotion": by_promotion, "a_vs_b": a_vs_b}


def failure_analysis(
    analysis: Analysis, panel: pd.DataFrame, forecasts: pd.DataFrame
) -> pd.DataFrame:
    """The largest errors of the main model at the failure horizon, classified, with typical cases."""
    rules = analysis.settings["failures"]
    model, h = analysis.settings["main_model"], rules["horizon"]
    main = forecasts.loc[(forecasts["model"] == model) & (forecasts["h"] == h)]
    top = classify_errors(largest_errors(main, rules["n_largest"]), panel, rules)
    flags = panel[
        ["date", "store_nbr", "family", "onpromotion", "is_holiday_any", "is_event"]
    ].rename(columns={"date": "target_date"})
    top = top.merge(flags, on=["target_date", "store_nbr", "family"], how="left")
    top["weekday"] = top["target_date"].dt.day_of_week.map(dict(enumerate(WEEKDAYS)))
    columns = [
        "target_date", "weekday", "origin_date", "store_nbr", "family", "y_true", "y_pred", "error",
        "direction", "category", "onpromotion", "is_holiday_any", "is_event",
    ]  # fmt: skip
    analysis.save(top[columns], "largest_errors_gru_B_h7_test")
    cases = example_cases(top, rules["n_examples"])
    analysis.outputs.failure_cases(
        cases,
        panel,
        main,
        model,
        h,
        rules["example_window_days"],
        "failure_cases",
    )
    return top[columns]


def residual_analysis(
    analysis: Analysis, panel: pd.DataFrame, forecasts: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Autocorrelation of the main model's residuals per family, and their weekday / day-of-month profile."""
    rules = analysis.settings["residuals"]
    model, h = analysis.settings["main_model"], rules["horizon"]
    main = forecasts.loc[(forecasts["model"] == model) & (forecasts["h"] == h)].copy()
    main["residual"] = (main["y_pred"] - main["y_true"]).where(main["mask"] == 1)

    acf_by_family, acf_rows = {}, []
    for family, rows in main.groupby("family", observed=True):
        # Family total over the stores: one residual series per family, so the
        # usual white-noise band applies to it.
        series = rows.groupby("target_date")["residual"].sum(min_count=1).sort_index()
        acf = residual_acf(series.to_numpy(), rules["max_lag"])
        acf_by_family[family] = acf
        bound = acf_bound(int(series.notna().sum()), rules["confidence_z"])
        acf_rows += [
            {
                "family": family,
                "lag": lag,
                "acf": value,
                "bound": bound,
                "outside_band": abs(value) > bound,
            }
            for lag, value in enumerate(acf, start=1)
        ]
    acf_table = pd.DataFrame(acf_rows)
    analysis.save(acf_table, "residual_acf_gru_B_h7_test")
    analysis.outputs.acf(
        acf_by_family,
        acf_table["bound"].max(),
        f"Autocorrelation of {model} residuals at h = {h} days, family totals over 10 stores (test)",
        "residual_acf",
    )

    calendar = panel[
        ["date", "store_nbr", "family", "day_of_month", PAYDAY_FLAG]
    ].rename(columns={"date": "target_date"})
    main = main.merge(calendar, on=["target_date", "store_nbr", "family"], how="left")
    main["weekday"] = main["target_date"].dt.day_of_week.map(dict(enumerate(WEEKDAYS)))
    is_last_day = main["target_date"].dt.is_month_end
    main["day_label"] = np.where(
        is_last_day, LAST_DAY, main["day_of_month"].astype(str)
    )
    main["payday"] = np.where(
        main[PAYDAY_FLAG] == 1, "payday (15th, last day)", "other day"
    )
    by_weekday = (
        error_table(main, ["weekday"])
        .set_index("weekday")
        .reindex(WEEKDAYS)
        .reset_index()
    )
    by_day = error_table(main, ["day_label"])
    day_order = [
        str(day) for day in range(1, 32) if str(day) in set(by_day["day_label"])
    ] + [LAST_DAY]
    by_day = by_day.set_index("day_label").reindex(day_order).reset_index()
    by_payday = error_table(main, ["payday"])
    analysis.save(by_weekday, "residual_by_weekday_gru_B_h7_test")
    analysis.save(by_day, "residual_by_day_of_month_gru_B_h7_test")
    analysis.save(by_payday, "residual_by_payday_gru_B_h7_test")
    analysis.outputs.grouped_bars(
        {
            "By weekday of the target day": by_weekday.set_index("weekday")[
                ["bias"]
            ].rename(columns={"bias": model}),
            "By day of month (last = last day of the month; 15 and last are paydays)": by_day.set_index(
                "day_label"
            )[["bias"]].rename(columns={"bias": model}),
        },
        f"Mean residual of {model} at h = {h} days as bias = sum(forecast - actual) / sum(actual) (test)",
        "Target day",
        "Bias (share of actual sales)",
        "residual_calendar",
        highlight={
            "By day of month (last = last day of the month; 15 and last are paydays)": [
                "15",
                LAST_DAY,
            ]
        },
    )
    return {"acf": acf_table, "weekday": by_weekday, "day": by_day, "payday": by_payday}


def seasonal_naive_check(
    analysis: Analysis, panel: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Open question: why the 52-week naive forecast is worse on test than on validation."""
    settings = analysis.settings["seasonal_naive_check"]
    reference, h = analysis.settings["seasonal_reference"], settings["horizon"]
    rows_by_month, rows_by_flag = [], []
    for period, read in (
        ("val", analysis.val_forecast),
        ("test", analysis.test_forecast),
    ):
        for label in (reference, analysis.config["evaluation"]["baseline_model"]):
            forecast = read(label)
            forecast = forecast.loc[forecast["h"] == h]
            forecast = with_reference_flag(
                forecast, panel, settings["lag"], EARTHQUAKE_FLAG
            )
            forecast["target_month"] = forecast["target_date"].dt.strftime("%Y-%m")
            rows_by_month.append(
                error_table(forecast, ["model", "target_month"]).assign(period=period)
            )
            if label == reference:
                flag = f"reference_{EARTHQUAKE_FLAG}"
                rows_by_flag.append(
                    error_table(forecast, ["model", flag]).assign(period=period)
                )
                rows_by_flag.append(
                    error_table(forecast, ["model"]).assign(
                        period=period, **{flag: "all"}
                    )
                )
    by_month = pd.concat(rows_by_month, ignore_index=True)
    by_flag = pd.concat(rows_by_flag, ignore_index=True)
    analysis.save(by_month, "seasonal_naive_by_month")
    analysis.save(by_flag, "seasonal_naive_by_reference_period")

    # Year-on-year level of the subset: sales of a month / sales 12 months earlier (open days).
    open_days = panel.loc[panel["is_closed"] == 0]
    monthly = open_days.groupby(open_days["date"].dt.to_period("M"))["sales"].sum()
    days = open_days.groupby(open_days["date"].dt.to_period("M"))["date"].nunique()
    per_day = monthly / days  # per open day, so a partial month stays comparable
    growth = (
        (per_day / per_day.shift(12))
        .dropna()
        .rename("year_on_year_ratio")
        .reset_index()
    )
    growth["date"] = growth["date"].astype(str)
    growth = growth.rename(columns={"date": "month"})
    analysis.save(growth, "subset_year_on_year_level")

    panels = {}
    for period in ("val", "test"):
        rows = by_month.loc[by_month["period"] == period]
        table = rows.pivot(index="target_month", columns="model", values="wape")
        table[f"{reference} bias"] = rows.loc[rows["model"] == reference].set_index(
            "target_month"
        )["bias"]
        panels[
            f"{'Validation' if period == 'val' else 'Test'} period, h = {h} days"
        ] = table
    analysis.outputs.grouped_bars(
        panels,
        f"Seasonal-naive forecasts by target month: WAPE, and bias of {reference}",
        "Target month",
        "WAPE / bias (share of actual sales)",
        "seasonal_naive_by_month",
    )
    return {"by_month": by_month, "by_flag": by_flag, "growth": growth}


def horizon_profile(analysis: Analysis, panel: pd.DataFrame) -> pd.DataFrame:
    """Open question: the validation bump at h = 15-18 days and dip at h = 22, with and without earthquake targets."""
    labels = ["gru_B", "transformer_B", "lgbm_B", "naive_mean4w"]
    flags = (
        panel[["date", EARTHQUAKE_FLAG]]
        .drop_duplicates()
        .rename(columns={"date": "target_date"})
    )
    tables = []
    for label in labels:
        forecast = analysis.val_forecast(label).merge(
            flags, on="target_date", how="left"
        )
        full = error_table(forecast, ["model", "h"]).assign(targets="all")
        kept = forecast.loc[forecast[EARTHQUAKE_FLAG] == 0]
        tables += [
            full,
            error_table(kept, ["model", "h"]).assign(
                targets="excluding 2016-04-16 ... 05-16"
            ),
        ]
    profile = pd.concat(tables, ignore_index=True)
    analysis.save(profile, "val_wape_by_horizon_earthquake")
    analysis.outputs.lines(
        {
            f"Target days: {targets}": profile.loc[profile["targets"] == targets].pivot(
                index="h", columns="model", values="wape"
            )[labels]
            for targets in profile["targets"].unique()
        },
        "Validation WAPE by horizon (248 origins, forecast = mean over seeds)",
        "Horizon h (days after the origin)",
        "WAPE (total abs. error / total sales)",
        "val_horizon_profile",
    )
    return profile


def analyse_models(analysis: Analysis, panel: pd.DataFrame) -> dict[str, Any]:
    """Run every analysis in turn; returns the tables the console summary shows.

    Args:
        analysis: Settings, forecast readers and outputs.
        panel: The full panel (test period included), read once the single
            test evaluation is complete (``load_analysis_panel``).
    """
    settings = analysis.settings
    labels = [*settings["models"], settings["history_model"]]
    forecasts = pd.concat(
        [analysis.test_forecast(label) for label in labels], ignore_index=True
    )

    overall = overall_table(analysis, forecasts)
    analysis.save(overall, "overall_test")

    chosen = representative_figures(analysis, panel, forecasts)
    analysis.save(chosen, "representative_series")
    origins = fan_figure(analysis, panel, forecasts, chosen)

    slice_comparisons(
        analysis, panel, forecasts.loc[forecasts["model"].isin(settings["models"])]
    )

    sliced = attach_target_slices(
        forecasts.loc[forecasts["h"].isin(settings["slice_horizons"])], panel
    )
    day_types = holiday_analysis(analysis, panel, sliced)
    promotions = promotion_analysis(analysis, panel, sliced)
    top = failure_analysis(analysis, panel, forecasts)
    residuals = residual_analysis(analysis, panel, forecasts)
    naive = seasonal_naive_check(analysis, panel)
    profile = horizon_profile(analysis, panel)
    return {
        "overall": overall,
        "chosen": chosen,
        "origins": origins,
        "day_types": day_types,
        "promotions": promotions,
        "top": top,
        "residuals": residuals,
        "naive": naive,
        "profile": profile,
    }
