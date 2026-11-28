"""``analysis``: the model analysis on the stored forecasts (test period, plus validation)."""

from __future__ import annotations

import argparse

from src.interfaces.commands.base import Command, register


@register
class AnalysisCommand(Command):
    """Tables and figures of the model analysis; reads stored forecasts only."""

    name = "analysis"
    help = (
        "Model analysis on the stored forecasts "
        "(test period, plus validation for two open questions)."
    )

    def run(self, args: argparse.Namespace) -> int:
        from src.application.analysis.diagnostics import load_analysis_panel
        from src.application.analysis.model_analysis import Analysis, analyse_models
        from src.infrastructure.analysis_outputs import FileAnalysisOutputs
        from src.infrastructure.config import load_config
        from src.infrastructure.paths import (
            ABLATION_DIR,
            ANALYSIS_CONFIG_PATH,
            BASE_CONFIG_PATH,
            PROJECT_ROOT,
        )
        from src.interfaces.composition import panel_source, result_store

        config = load_config(BASE_CONFIG_PATH)
        settings = load_config(ANALYSIS_CONFIG_PATH)
        results_dir = PROJECT_ROOT / config["paths"]["results"]
        test_dir = results_dir / "test"
        outputs = FileAnalysisOutputs(
            PROJECT_ROOT / settings["output_dir"],
            results_dir / "figures",
            settings["figure_prefix"],
            config["figures"]["dpi"],
            settings["output_dir"],
        )
        analysis = Analysis(
            config,
            settings,
            test_results=result_store(config, test_dir),
            val_results=result_store(config),
            ablation_results=result_store(config, ABLATION_DIR),
            outputs=outputs,
        )
        # The test period is read only once the single test evaluation is summarised.
        panel = load_analysis_panel(
            config, test_dir / "test_summary.csv", panel_source()
        )
        found = analyse_models(analysis, panel)
        print_summary(found)
        return 0


def print_summary(found: dict) -> None:
    """The console summary of the analysis."""
    print(found["overall"].to_string(index=False, float_format="%.4f"))
    print("\nRepresentative series (train period, open days; a series is used once):")
    print(found["chosen"].to_string(index=False))
    print("Fan origins:", [o.date().isoformat() for o in found["origins"]])
    print("\nHoliday / event days vs other days:")
    print(found["day_types"].to_string(index=False, float_format="%.4f"))
    promotions = found["promotions"]
    print("\nPromotion shares (all families):")
    print(
        promotions["shares"]
        .loc[promotions["shares"]["family"] == "all"]
        .to_string(index=False)
    )
    print(promotions["a_vs_b"].to_string(index=False, float_format="%.4f"))
    print("\nLargest errors of the main model:")
    print(found["top"].to_string(index=False, float_format="%.1f"))
    residuals = found["residuals"]
    outside = residuals["acf"].loc[residuals["acf"]["outside_band"]]
    print("\nResidual autocorrelation outside the band:")
    print(outside.to_string(index=False, float_format="%.3f"))
    print(residuals["weekday"].to_string(index=False, float_format="%.4f"))
    print(residuals["payday"].to_string(index=False, float_format="%.4f"))
    naive = found["naive"]
    print("\nSeasonal-naive check:")
    print(naive["by_flag"].to_string(index=False, float_format="%.4f"))
    print(naive["by_month"].to_string(index=False, float_format="%.4f"))
    profile = found["profile"]
    print("\nValidation WAPE by horizon (h 12 ... 24):")
    shown = profile.loc[profile["h"].between(12, 24)].pivot(
        index="h", columns=["targets", "model"], values="wape"
    )
    print(shown.to_string(float_format="%.4f"))
