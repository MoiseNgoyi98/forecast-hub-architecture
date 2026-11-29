# Data card - `data/processed/panel.parquet`

Produced by `python -m src.interfaces.cli build-panel`. Column definitions come from `src/domain/schema.py`; feature code must read `availability` from there.

## Columns

| column | dtype | availability | description | source |
|---|---|---|---|---|
| `date` | datetime64[ns] | known_future | Calendar day. | calendar |
| `store_nbr` | int16 | static | Store identifier. | train.csv |
| `family` | category | static | Product family. | train.csv |
| `sales` | float32 | target | Daily sales (units, or kg for weighed families); never rounded or imputed. 0 on inserted December 25 rows. | train.csv |
| `onpromotion` | int32 | known_future | Number of items of the family on promotion (planned in advance). 0 on December 25. | train.csv |
| `promo_recorded` | int8 | known_future | 1 from 2014-04-01, when onpromotion starts being recorded (D5). | rule D5 |
| `is_closed_calendar` | int8 | known_future | 1 on December 25 and January 1, when every store is closed (D3). | rule D3 |
| `is_closed` | int8 | flag | 1 if the store is closed: calendar closure (D3), whole-store zero stretch or before the store's first sale. Excluded from targets and metrics. | rule D3 + train.csv |
| `day_of_week` | int8 | known_future | 0 = Monday ... 6 = Sunday. | calendar |
| `day_of_month` | int8 | known_future | 1 ... 31. | calendar |
| `month` | int8 | known_future | 1 ... 12. | calendar |
| `week_of_year` | int8 | known_future | ISO week number. | calendar |
| `is_payday` | int8 | known_future | 1 on the 15th and the last day of the month. | calendar |
| `earthquake_period` | int8 | flag | 1 during the Manabi earthquake period (`panel.earthquake_period` in the config). Not known in advance: analysis only, never a model input. | calendar |
| `holiday_national` | int8 | known_future | National day off (D7). | holidays_events.csv |
| `holiday_regional` | int8 | known_future | Regional day off in the store's state (D7). | holidays_events.csv |
| `holiday_local` | int8 | known_future | Local day off in the store's city (D7). | holidays_events.csv |
| `is_event` | int8 | known_future | Planned event (not a day off) applying to the store; unforeseeable events (earthquake) excluded. | holidays_events.csv |
| `is_work_day` | int8 | known_future | Weekend day turned into a working day (not a holiday). | holidays_events.csv |
| `is_holiday_any` | int8 | known_future | National, regional or local day off. | holidays_events.csv |
| `oil_price` | float32 | past_only | WTI oil price, daily, forward-filled only (no backfill, no interpolation). | oil.csv |
| `transactions` | float32 | past_only | Store transactions; NaN where absent, never filled (D6). | transactions.csv |
| `transactions_missing` | int8 | past_only | 1 where transactions is absent (D6). | transactions.csv |
| `city` | category | static | Store city. | stores.csv |
| `state` | category | static | Store state. | stores.csv |
| `type` | category | static | Store type (A-E). | stores.csv |
| `cluster` | int8 | static | Store cluster. | stores.csv |

Availability: `target` = value to forecast (lagged values only as inputs); `known_future` = known for every horizon date; `past_only` = values dated <= origin only; `static` = constant per series; `flag` = masking or analysis only, never a model input.

## Summary

- Rows: 84,350 = 50 series x 1,687 days (2013-01-02 to 2017-08-15); duplicate keys: 0.
- Stores: [44, 45, 47, 3, 46, 51, 11, 50, 37, 38]; families: ['GROCERY I', 'CLEANING', 'BREAD/BAKERY', 'MEATS', 'DELI'] (`configs/subset.yaml`).
- Closed rows (`is_closed = 1`): 400 (400 calendar closures D3, 0 store-specific closures or pre-opening). Dates: 2013-12-25, 2014-01-01, 2014-12-25, 2015-01-01, 2015-12-25, 2016-01-01, 2016-12-25, 2017-01-01.
- Holidays in the panel: 81 national day-off dates; 0 regional and 71 local day-off store-days; 25 event dates; 5 work-day dates.
- Oil: 524 panel days without a price in oil.csv (weekends and NaN), 0 missing after forward fill.
- Transactions: 100 store-days missing (80 of them on closed days); kept as NaN with `transactions_missing = 1`.

## External and auxiliary variables

| variable | source | access date | terms of use | geographic mapping | units | time zone | aggregation | missing-data treatment | availability at the origin |
|---|---|---|---|---|---|---|---|---|---|
| oil (`oil_price`) | https://www.kaggle.com/competitions/store-sales-time-series-forecasting, `oil.csv` | 2026-11-11 | Kaggle competition rules: used for this project only, not redistributed, not in the repository | One national series, same value for every store | `dcoilwtico`: WTI crude oil price in USD per barrel | Calendar dates, Ecuador local time, no time of day; daily granularity | Daily values as provided, no resampling; reindexed to calendar days and forward-filled | Forward fill only, no backfill or interpolation: weekends, holidays and missing prices take the last earlier price; the panel starts on 2013-01-02, so no leading gap remains (D4) | `past_only`: values dated <= origin |
| transactions (`transactions`) | https://www.kaggle.com/competitions/store-sales-time-series-forecasting, `transactions.csv` | 2026-11-11 | Kaggle competition rules: used for this project only, not redistributed, not in the repository | By `store_nbr`: one value per store and day, shared by the five families of the store | Number of transactions per store and day | Calendar dates, Ecuador local time, no time of day; daily granularity | Daily values as provided, no resampling | Never filled: NaN with `transactions_missing = 1` (D6); in the features the standardised value is set to 0 where missing, next to the indicator | `past_only`: values dated <= origin, ablation group C only |
| holidays and events (`holiday_*`, `is_event`, `is_work_day`, `is_holiday_any`) | https://www.kaggle.com/competitions/store-sales-time-series-forecasting, `holidays_events.csv` | 2026-11-11 | Kaggle competition rules: used for this project only, not redistributed, not in the repository | National rows to every store, regional rows by store `state`, local rows by store `city` (`stores.csv`) | 0/1 flags | Calendar dates, Ecuador local time, no time of day; daily granularity | Daily values as provided, no resampling; duplicate rows of a date and scope combined into one row (maximum of each flag) before the join (D7) | A date absent from the file is a normal day (flags 0); `transferred` rows are normal days, Transfer rows are days off (D7); unforeseeable events (earthquake) are excluded from `is_event` | `known_future`: published in advance |

No weather data are added (external data are optional), and the dataset has no price column, so price features are not available.

## Known limitations

- `is_event`: Black Friday and Cyber Monday are recorded in holidays_events.csv only from 2014; their 2013 dates are not flagged (no hand-made rows are added to the source data).
- `is_event` keeps the 2014 World Cup rows as date-only events, knockout rounds included (dates fixed in advance; they occur in TRAIN only and never recur in VAL/TEST).
- `holiday_regional` is 0 on every day (0 store-days): no selected store lies in a state with a regional holiday, so the column is kept in the panel but not used as a model feature.

## Figure

`results/figures/clean_example_series_train.png` (TRAIN only): the example series is zero exactly on the flagged closed days (December 25 and January 1), while days off (holidays) sit within the normal sales range, so a holiday is not a closure.
