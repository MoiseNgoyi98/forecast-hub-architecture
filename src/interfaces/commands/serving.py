"""``forecast``: one forecast of the stored final models, through the forecast service."""

from __future__ import annotations

import argparse

from src.interfaces.commands.base import Command, register


@register
class ForecastCommand(Command):
    """Print the 28-day forecast of one series (no training, no scoring)."""

    name = "forecast"
    help = "Forecast one series with a stored final model (no training, no scoring)."

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--store", type=int, required=True, help="store_nbr")
        parser.add_argument("--family", required=True, help="product family")
        parser.add_argument(
            "--origin",
            required=True,
            help="last day of known sales, YYYY-MM-DD (at most the validation end)",
        )
        parser.add_argument(
            "--model", default=None, help="model name (default: configs/serving.yaml)"
        )

    def run(self, args: argparse.Namespace) -> int:
        from src.application.serving import ServingError
        from src.infrastructure.config import load_config
        from src.infrastructure.paths import BASE_CONFIG_PATH, SERVING_CONFIG_PATH
        from src.interfaces.composition import forecast_service

        service = forecast_service(
            load_config(BASE_CONFIG_PATH), load_config(SERVING_CONFIG_PATH)
        )
        try:
            result = service.forecast(args.store, args.family, args.model, args.origin)
        except ServingError as refused:
            raise SystemExit(str(refused)) from refused
        sample = (
            " (in-sample: the final refit saw these days)" if result.in_sample else ""
        )
        print(
            f"{result.model} ({', '.join(result.runs)}): store {result.store_nbr}, "
            f"{result.family}, origin {result.origin.date()}{sample}"
        )
        print(result.forecasts.to_string(index=False, float_format="%.2f"))
        return 0
