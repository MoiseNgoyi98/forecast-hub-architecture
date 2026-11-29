"""``report-env``: the environment and compute-budget documents, from the run registry."""

from __future__ import annotations

import argparse

from src.interfaces.commands.base import Command, register


@register
class ReportEnvCommand(Command):
    """Write docs/forecasting/environment.md and docs/forecasting/compute_budget.md."""

    name = "report-env"
    help = "Write the environment and compute-budget documents from the run registry."

    def run(self, args: argparse.Namespace) -> int:
        from src.application.environment import compute_budget, training_devices
        from src.infrastructure.config import load_config
        from src.infrastructure.paths import (
            BASE_CONFIG_PATH,
            FORECASTING_DOCS,
        )
        from src.infrastructure.reporting.environment import (
            compute_budget_document,
            environment_document,
        )
        from src.infrastructure.run_registry import environment, git_state, subset_hash
        from src.interfaces.composition import run_registry

        config = load_config(BASE_CONFIG_PATH)
        try:
            runs = run_registry(config).rows()
        except FileNotFoundError as missing:
            raise SystemExit(str(missing)) from missing

        commit, dirty = git_state()
        docs = FORECASTING_DOCS
        (docs / "environment.md").write_text(
            environment_document(
                config,
                environment(),
                commit,
                dirty,
                subset_hash(),
                training_devices(runs),
            ),
            encoding="utf-8",
        )
        sections = {
            name: None
            if section is None
            else (
                section.minutes,
                section.total_s,
                section.n_runs,
            )
            for name, section in compute_budget(runs).items()
        }
        budget = compute_budget_document(
            sections["final"], sections["test"], sections["dropped"], sections["all"]
        )
        (docs / "compute_budget.md").write_text(budget, encoding="utf-8")
        print(budget)
        print(
            "Wrote docs/forecasting/environment.md and docs/forecasting/compute_budget.md"
        )
        return 0
