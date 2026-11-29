"""Data commands: ``audit``, ``select-subset``, ``build-panel``, ``build-features``.

Each command loads its inputs, calls one use case of ``src/application`` and
writes the result through the reporting and plotting adapters, to the same
paths as before.
"""

from __future__ import annotations

import argparse
import time
from datetime import date

from src.interfaces.commands.base import Command, register

MEGABYTE = 1024**2


@register
class AuditCommand(Command):
    """Audit the raw data: summary, tables, figures and docs/forecasting/audit_report.md."""

    name = "audit"
    help = "Audit the raw data and write numbers, tables, figures and a report."

    def run(self, args: argparse.Namespace) -> int:
        from src.application.audit import RAW_FILES, audit_data
        from src.infrastructure.config import load_config
        from src.infrastructure.paths import (
            BASE_CONFIG_PATH,
            FORECASTING_DOCS,
            PROJECT_ROOT,
        )
        from src.infrastructure.plotting.audit import write_audit_figures
        from src.infrastructure.raw_data import load_raw
        from src.infrastructure.reporting.audit_report import (
            write_audit_files,
            write_report,
        )

        start_time = time.perf_counter()
        config = load_config(BASE_CONFIG_PATH)
        results_dir = PROJECT_ROOT / config["paths"]["results"]
        audit_dir = results_dir / "audit"
        figures_dir = results_dir / "figures"
        audit_dir.mkdir(parents=True, exist_ok=True)
        figures_dir.mkdir(parents=True, exist_ok=True)

        report = audit_data({name: load_raw(name) for name in RAW_FILES}, config)

        write_audit_files(report, audit_dir)
        figure_paths = write_audit_figures(report, figures_dir, config["figures"])
        write_report(report, config, FORECASTING_DOCS / "audit_report.md")

        summary = report.summary
        structure = summary["train_structure_full_range"]
        behaviour = summary["train_behaviour"]
        print("Audit summary")
        print(
            f"  train rows: {structure['actual_rows']:,} (expected {structure['expected_rows']:,})"
        )
        print(f"  missing dates: {structure['missing_calendar_dates']}")
        print(
            f"  duplicates: {structure['n_duplicate_key_rows']}, "
            f"negative sales: {structure['n_negative_sales']}"
        )
        print(f"  stores opened late: {behaviour['stores_opened_late']}")
        print(
            f"  stores without TRAIN sales: {behaviour['stores_without_sales_in_train']}"
        )
        print(f"  store closures: {len(behaviour['store_closures'])}")
        print(f"  first promotion: {behaviour['first_promo_date']}")
        print(
            f"  families with low-level months: {len(behaviour['family_low_level_months'])}"
        )
        print(f"  oil missing prices: {summary['oil']['n_missing_prices']}")
        print(
            "  sales without transactions (TRAIN): "
            f"{summary['transactions_train']['n_sales_without_transactions']}"
        )
        print(
            f"  figures: {len(figure_paths)} in {figures_dir.relative_to(PROJECT_ROOT)}"
        )
        print(f"Runtime: {time.perf_counter() - start_time:.1f} s")
        return 0


@register
class SelectSubsetCommand(Command):
    """Select the subset on TRAIN rows and freeze it in configs/subset.yaml."""

    name = "select-subset"
    help = (
        "Select the 10 stores x 5 families subset and freeze it in configs/subset.yaml."
    )

    def run(self, args: argparse.Namespace) -> int:
        from src.application.subset import select_subset
        from src.infrastructure.config import load_config
        from src.infrastructure.paths import (
            BASE_CONFIG_PATH,
            PROJECT_ROOT,
            SUBSET_CONFIG_PATH,
        )
        from src.infrastructure.raw_data import load_raw
        from src.infrastructure.reporting.subset import (
            write_structural_check,
            write_subset_config,
        )

        config = load_config(BASE_CONFIG_PATH)
        choice = select_subset(load_raw("train"), load_raw("stores"), config)
        write_subset_config(
            choice.stores,
            choice.families,
            choice.selection_rule,
            choice.train_end,
            date.today().isoformat(),
            SUBSET_CONFIG_PATH,
        )

        print(f"Selected stores (TRAIN up to {choice.train_end}):")
        print(
            choice.store_table.loc[
                choice.stores, ["city", "type", "cluster", "total_sales", "rank"]
            ]
            .rename(columns={"total_sales": "train_volume", "rank": "volume_rank"})
            .to_string(float_format="{:,.0f}".format)
        )
        print("\nSelected families:")
        print(
            choice.family_table.loc[
                choice.families, ["total_sales", "rank", "zero_share_after_opening"]
            ]
            .rename(columns={"total_sales": "train_volume", "rank": "volume_rank"})
            .to_string(formatters={"train_volume": "{:,.0f}".format})
        )

        out_path = (
            PROJECT_ROOT
            / config["paths"]["results"]
            / "audit"
            / "subset_structural_check.json"
        )
        write_structural_check(choice.check, out_path)
        print("\nStructural check (pass/fail only):")
        for name, result in choice.check.items():
            print(
                f"  {name}: pass={result['pass']}, "
                f"all-zero family months={len(result['family_months_all_zero'])}, "
                f"store zero stretches={len(result['store_zero_stretches'])}"
            )
        print(
            f"\nWrote {SUBSET_CONFIG_PATH.relative_to(PROJECT_ROOT)} and "
            f"{out_path.relative_to(PROJECT_ROOT)}"
        )
        return 0


@register
class BuildPanelCommand(Command):
    """Build the clean daily panel, its data card and one TRAIN-period figure."""

    name = "build-panel"
    help = "Build the clean daily panel of the 50 selected series."

    def run(self, args: argparse.Namespace) -> int:
        from src.application.panel import RAW_FILES, build_clean_panel
        from src.infrastructure.config import load_config
        from src.infrastructure.panel_store import panel_path
        from src.infrastructure.paths import (
            BASE_CONFIG_PATH,
            FORECASTING_DOCS,
            PROJECT_ROOT,
            SUBSET_CONFIG_PATH,
        )
        from src.infrastructure.plotting.panel import plot_example_series
        from src.infrastructure.raw_data import load_raw
        from src.infrastructure.reporting.data_card import write_data_card
        from src.interfaces.composition import panel_source

        start_time = time.perf_counter()
        config = load_config(BASE_CONFIG_PATH)
        subset_config = load_config(SUBSET_CONFIG_PATH)

        built = build_clean_panel(
            {name: load_raw(name) for name in RAW_FILES}, subset_config, config
        )
        panel_source().save(built.panel, config)
        write_data_card(built.summary, subset_config, FORECASTING_DOCS / "data_card.md")

        example = config["panel"]["example_series"]
        figure_path = (
            PROJECT_ROOT
            / config["paths"]["results"]
            / "figures"
            / "clean_example_series_train.png"
        )
        plot_example_series(
            built.panel,
            example["store_nbr"],
            example["family"],
            str(config["periods"]["train"][1]),
            figure_path,
            config["figures"]["dpi"],
        )

        print("Panel summary")
        for key, value in built.summary.items():
            print(f"  {key}: {value}")
        print(
            f"Wrote {panel_path(config).relative_to(PROJECT_ROOT)}, docs/forecasting/data_card.md, "
            f"{figure_path.relative_to(PROJECT_ROOT)}"
        )
        print(f"Runtime: {time.perf_counter() - start_time:.1f} s")
        return 0


@register
class BuildFeaturesCommand(Command):
    """Fit the feature scalers on the train period and check the training windows."""

    name = "build-features"
    help = "Fit the feature scalers on the train period and check the training windows."

    def run(self, args: argparse.Namespace) -> int:
        from src.application.features import fit_feature_scalers
        from src.domain.features import arrays_for_group
        from src.infrastructure.config import load_config, load_feature_config
        from src.infrastructure.feature_store import save_pipeline
        from src.infrastructure.panel_store import load_panel
        from src.infrastructure.paths import BASE_CONFIG_PATH, PROJECT_ROOT
        from src.infrastructure.torch.dataset import WindowDataset

        config = load_config(BASE_CONFIG_PATH)
        feature_config = load_feature_config()
        lookback, horizon = config["lookback"], config["output_length"]

        start = time.perf_counter()
        built = fit_feature_scalers(load_panel(config), config, feature_config)
        scaler_dir = PROJECT_ROOT / config["paths"]["models"] / "scalers"
        save_pipeline(built.pipeline, scaler_dir)
        print(
            f"Features of {len(built.features):,} panel rows in "
            f"{time.perf_counter() - start:.1f} s"
        )
        print(
            f"Scalers fitted on dates <= {built.train_end.date()}, "
            f"saved to {scaler_dir.relative_to(PROJECT_ROOT)}/"
        )
        train_origins, val_origins = built.train_origins, built.val_origins
        print(
            f"Training origins: {len(train_origins)} days "
            f"({train_origins[0].date()} ... {train_origins[-1].date()}); "
            f"validation origins: {len(val_origins)}"
        )

        # The windows a network would train on, per feature group.
        print("\ngroup  F_past  F_future  n_train  n_val  arrays_MB  build_s")
        for group in feature_config["groups"]:
            group_start = time.perf_counter()
            arrays = arrays_for_group(built.features, group, horizon, feature_config)
            train_set = WindowDataset(arrays, train_origins, lookback, horizon)
            val_set = WindowDataset(arrays, val_origins, lookback, horizon)
            elapsed = time.perf_counter() - group_start
            active = " (active)" if group == feature_config["active_group"] else ""
            print(
                f"{group:<6} {arrays.past.shape[2]:>6}  {arrays.future.shape[2]:>8}  "
                f"{len(train_set):>7,}  {len(val_set):>5,}  "
                f"{arrays.nbytes / MEGABYTE:>9.2f}  {elapsed:>7.2f}{active}"
            )
        return 0
