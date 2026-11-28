"""Audit of the raw data: every number and table of the audit report.

Structural checks use each file's full date range; everything about sales
behaviour uses the TRAIN period only (``periods.train`` in configs/base.yaml).
No cleaning is applied: the report only proposes a plan. Writing the summary,
tables, figures and report is the work of the reporting and plotting adapters.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.domain import audit
from src.domain.audit import WEEKDAY_NAMES, AuditReport

RAW_FILES = ("train", "stores", "oil", "holidays_events", "transactions")


def audit_data(raw: dict[str, pd.DataFrame], config: dict[str, Any]) -> AuditReport:
    """Compute every audit number and table from the raw files.

    Args:
        raw: The raw files by name (:data:`RAW_FILES`), every date included.
        config: The base configuration (``periods``, ``audit`` thresholds).
    """
    train_start, train_end = (str(d) for d in config["periods"]["train"])
    thresholds = config["audit"]

    train_full, stores = raw["train"], raw["stores"]
    train = audit.restrict_to_period(train_full, train_start, train_end)
    train_opened = audit.drop_pre_opening_rows(train)
    transactions_train = audit.restrict_to_period(
        raw["transactions"], train_start, train_end
    )

    first_sale = audit.first_positive_sale_date(train)
    closures = audit.store_closure_runs(train, thresholds["closure_min_days"])
    zero_family = audit.zero_sales_share(train, "family")
    zero_family_opened = audit.zero_sales_share(train_opened, "family")
    promo_share = audit.promo_share_by_year(train)
    new_year_ratio = audit.new_year_sales_ratio(train)
    never_selling = audit.never_selling_pairs(train_opened)
    level_ratio = audit.monthly_level_ratio(
        train_opened, thresholds["level_reference_quantile"]
    )

    summary = {
        "periods": config["periods"],
        "files": {name: audit.file_overview(df) for name, df in raw.items()},
        "train_structure_full_range": audit.train_structure(train_full),
        "train_behaviour": {
            "rows": len(train),
            "rows_after_store_opening": len(train_opened),
            "sales_skewness": round(float(train["sales"].astype("float64").skew()), 2),
            "sales_quantiles": {
                str(q): round(float(v), 2)
                for q, v in train["sales"].quantile([0.25, 0.5, 0.75, 0.99]).items()
            },
            "zero_share_overall": round(float((train["sales"] == 0).mean()), 4),
            "zero_share_overall_after_opening": round(
                float((train_opened["sales"] == 0).mean()), 4
            ),
            "median_store_first_sale_date": first_sale.median().date().isoformat(),
            "stores_opened_late": {
                str(s): d.date().isoformat()
                for s, d in audit.late_opening_stores(first_sale).items()
            },
            "stores_without_sales_in_train": [
                int(s) for s in first_sale.index[first_sale.isna()]
            ],
            "store_closures": [
                {
                    "store_nbr": int(r.store_nbr),
                    "start": r.start.date().isoformat(),
                    "end": r.end.date().isoformat(),
                    "length_days": int(r.length_days),
                }
                for r in closures.itertuples()
            ],
            "mostly_zero_families_after_opening": {
                f: round(float(s), 4)
                for f, s in zero_family_opened.items()
                if s > thresholds["mostly_zero_threshold"]
            },
            "n_never_selling_store_family_pairs_after_opening": len(never_selling),
            "family_low_level_months": audit.low_level_months(
                level_ratio, thresholds["level_drop_ratio"]
            ),
            "promo_share_by_year": {
                int(y): round(float(s), 4) for y, s in promo_share.items()
            },
            "first_promo_date": audit.first_promo_date(train).date().isoformat(),
            "new_year_sales_ratio_to_median_day": {
                d.date().isoformat(): round(float(r), 4)
                for d, r in new_year_ratio.items()
            },
            "weekday_mean_total_sales": {
                WEEKDAY_NAMES[d]: round(float(v), 1)
                for d, v in audit.weekday_profile(train).items()
            },
        },
        "oil": audit.oil_audit(raw["oil"]),
        "holidays_events": audit.holidays_audit(raw["holidays_events"], stores),
        "transactions_train": audit.transactions_coverage(train, transactions_train),
        "stores": audit.stores_audit(stores),
    }
    tables = {
        "zero_share_by_family_train": pd.DataFrame(
            {
                "zero_share_all_rows": zero_family,
                "zero_share_after_opening": zero_family_opened,
            }
        ).rename_axis("family"),
        "zero_share_by_store_train": pd.DataFrame(
            {
                "zero_share_all_rows": audit.zero_sales_share(train, "store_nbr"),
                "zero_share_after_opening": audit.zero_sales_share(
                    train_opened, "store_nbr"
                ),
            }
        ).rename_axis("store_nbr"),
        "store_first_sale_dates_train": first_sale.rename("first_sale_date").to_frame(),
        "store_closures_train": closures,
        "never_selling_pairs_train": never_selling,
        "family_ranking_train": audit.sales_ranking(train, "family"),
        "store_ranking_train": audit.sales_ranking(train, "store_nbr").join(
            stores.set_index("store_nbr")
        ),
        "family_monthly_level_ratio_train": level_ratio.rename_axis("month"),
        "daily_total_sales_train": audit.daily_total_sales(train),
    }
    return AuditReport(summary, tables)
