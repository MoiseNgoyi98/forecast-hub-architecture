# Data audit

Produced by `python -m src.interfaces.cli audit`; all numbers come from `results/audit/audit_summary.json`.
Structural checks use each file's full range; behaviour checks use TRAIN only (2013-01-01 to 2016-03-31).
No cleaning has been applied. The plan in section 4 is a proposal, reviewed before any cleaning is applied.

## 1. Files

| file | rows | columns | memory (MB) | min date | max date |
|---|---|---|---|---|---|
| train | 3,000,888 | 5 | 54.38 | 2013-01-01 | 2017-08-15 |
| stores | 54 | 5 | 0.00 | - | - |
| oil | 1,218 | 2 | 0.01 | 2013-01-01 | 2017-08-31 |
| holidays_events | 350 | 6 | 0.02 | 2012-03-02 | 2017-12-26 |
| transactions | 83,488 | 3 | 1.11 | 2013-01-01 | 2017-08-15 |

## 2. Key numbers

### train.csv structure (full range)

- 54 stores x 33 families x 1,684 dates = 3,000,888 expected rows; actual rows: 3,000,888.
- Missing calendar dates: 2013-12-25, 2014-12-25, 2015-12-25, 2016-12-25.
- Duplicate (date, store_nbr, family) rows: 0; negative sales: 0; missing values: 0.
- Families with fractional sales (share of positive rows): GROCERY I 16.5%, BREAD/BAKERY 47.2%, FROZEN FOODS 50.7%, SEAFOOD 55.9%, PREPARED FOODS 57.6%, DELI 69.4%, PRODUCE 80.3%, POULTRY 99.9%, MEATS 99.9%.

### train.csv behaviour (TRAIN period)

- Rows: 2,108,106 (1,898,688 after each store's first sale).
- Zero-sales share: 37.4% of all rows, 30.5% after store opening.
- Sales skewness: 6.71; quantiles (25/50/75/99%): 0.00 / 6.00 / 168.00 / 4,869.00.
- Median store first-sale date: 2013-01-02 (January 1 is a closure day). Stores opening later: 20 (2015-02-13), 21 (2015-07-24), 22 (2015-10-09), 29 (2015-03-20), 36 (2013-05-09), 42 (2015-08-21), 53 (2014-05-29). Stores with no sales in TRAIN: [52].
- Whole-store zero stretches > 14 days after opening: store 12 2015-03-30 to 2015-05-28 (60 d), store 14 2014-08-04 to 2014-09-10 (38 d), store 24 2014-04-14 to 2014-07-23 (101 d), store 30 2013-07-08 to 2013-07-30 (23 d).
- Never-selling store x family pairs (after opening): 98.
- Share of rows on promotion by year: 2013: 0.0%, 2014: 10.0%, 2015: 20.9%, 2016: 21.5%; first promotion recorded on 2014-04-01.
- January 1 total / median daily total: 2013-01-01: 0.005, 2014-01-01: 0.016, 2015-01-01: 0.024, 2016-01-01: 0.031.

Top 10 families by TRAIN volume:

| family | total_sales | share | rank | zero_share_all_rows | zero_share_after_opening |
|---|---|---|---|---|---|
| GROCERY I | 219,934,848 | 0.3333 | 1 | 0.1051 | 0.0064 |
| BEVERAGES | 126,260,216 | 0.1914 | 2 | 0.1051 | 0.0064 |
| CLEANING | 64,892,784 | 0.0983 | 3 | 0.1051 | 0.0064 |
| PRODUCE | 60,533,592 | 0.0917 | 4 | 0.3940 | 0.3272 |
| DAIRY | 40,082,532 | 0.0607 | 5 | 0.1051 | 0.0064 |
| BREAD/BAKERY | 27,426,348 | 0.0416 | 6 | 0.1051 | 0.0064 |
| POULTRY | 21,388,026 | 0.0324 | 7 | 0.1053 | 0.0066 |
| MEATS | 21,214,548 | 0.0322 | 8 | 0.1051 | 0.0064 |
| PERSONAL CARE | 15,918,710 | 0.0241 | 9 | 0.1051 | 0.0064 |
| DELI | 15,870,103 | 0.0241 | 10 | 0.1051 | 0.0064 |

Top 15 stores by TRAIN volume:

| store_nbr | total_sales | share | rank | city | type | zero_share_after_opening |
|---|---|---|---|---|---|---|
| 44 | 39,130,184 | 0.0593 | 1 | Quito | A | 0.2269 |
| 45 | 33,784,712 | 0.0512 | 2 | Quito | A | 0.2412 |
| 47 | 31,763,974 | 0.0481 | 3 | Quito | A | 0.2386 |
| 3 | 31,462,144 | 0.0477 | 4 | Quito | D | 0.2361 |
| 46 | 26,753,394 | 0.0405 | 5 | Quito | A | 0.2396 |
| 49 | 25,351,550 | 0.0384 | 6 | Quito | A | 0.2422 |
| 48 | 23,134,688 | 0.0351 | 7 | Quito | A | 0.2585 |
| 51 | 21,056,120 | 0.0319 | 8 | Guayaquil | A | 0.2465 |
| 8 | 18,999,250 | 0.0288 | 9 | Quito | D | 0.2464 |
| 11 | 18,325,774 | 0.0278 | 10 | Cayambe | B | 0.2948 |
| 50 | 18,259,396 | 0.0277 | 11 | Ambato | A | 0.2526 |
| 9 | 16,876,160 | 0.0256 | 12 | Quito | B | 0.2694 |
| 7 | 16,518,031 | 0.0250 | 13 | Quito | D | 0.2539 |
| 6 | 15,951,038 | 0.0242 | 14 | Quito | D | 0.2680 |
| 24 | 14,772,597 | 0.0224 | 15 | Guayaquil | D | 0.3252 |

### Other files

- oil.csv: 1,218 rows, 2013-01-01 to 2017-08-31; 43 missing prices (first row missing: True); 486 calendar days absent, of which 0 weekdays (only weekends are absent).
- holidays_events.csv: 350 rows, 2012-03-02 to 2017-12-26. By type: {'Holiday': 221, 'Event': 56, 'Additional': 51, 'Transfer': 12, 'Bridge': 5, 'Work Day': 5}. By locale: {'National': 174, 'Local': 152, 'Regional': 24}. Transferred: {'False': 338, 'True': 12}. Dates appearing more than once: 38 extra rows (7 with the same date and locale_name).
- Local locale_names not matching a store city: none; Regional locale_names not matching a store state: none. Store cities with no local holiday: ['Babahoyo', 'Daule', 'Playas'].
- transactions.csv (TRAIN): 57,051 store-days vs 57,167 store-days with sales > 0; 116 store-days with sales but no transactions, 0 the reverse. Dates: {'2013-06-19': 4, '2014-01-02': 1, '2014-03-24': 1, '2016-01-01': 1, '2016-01-02': 17, '2016-01-03': 53, '2016-01-04': 39}.
- stores.csv: 54 stores; by type {'D': 18, 'C': 15, 'A': 9, 'B': 8, 'E': 4}; 17 clusters, 22 cities, 16 states.

## 3. Findings

### Known dataset pitfalls

- **December 25 missing**: CONFIRMED; the only missing dates are 2013-12-25, 2014-12-25, 2015-12-25, 2016-12-25.
- **January 1 near zero**: CONFIRMED; the January 1 total is at most 3.1% of a median day.
- **Stores opening during the period**: CONFIRMED; 7 stores open after 2013-01-02 and 1 has no sales at all in TRAIN.
- **Almost-always-zero families**: CONFIRMED; zero share > 90% after opening: BOOKS (100.0%), BABY CARE (97.4%).
- **Earthquake 2016-04-16**: NOT CHECKED; it falls in the validation period, so its effect is not audited here (scope rule). The flag can still be built from the calendar alone.
- **Payday (15th and month end)**: NOT CHECKED in this step (feature analysis belongs to a later EDA step).
- **Transferred holidays**: CONFIRMED consistent; 12 rows with transferred=True and 12 'Transfer' rows; every Local / Regional locale_name matches a store city / state.
- **Oil gaps**: CONFIRMED; 43 missing prices plus all weekends absent. New detail: the very first row (2013-01-01) is missing, so forward-fill alone leaves one NaN.
- **Skewed sales**: CONFIRMED; skewness 6.71, median 6.0 vs 99th percentile 4,869.0.

### New pitfalls

- **Family-wide recording gaps and level shifts (most important)**: months whose mean daily sales fall below 60% of the family's reference month (quantile 0.75 of its monthly levels), computed after store opening (ratios in `results/audit/family_monthly_level_ratio_train.csv`):

  - BABY CARE: 2013-01..2014-06, 2014-08, 2014-10..2014-11, 2015-01..2015-05, 2015-10..2015-11
  - BEVERAGES: 2013-01..2013-12, 2014-02, 2014-04..2014-06, 2014-08, 2015-01..2015-04
  - CELEBRATION: 2013-01..2013-12, 2014-02, 2014-04..2014-06, 2014-08, 2015-01..2015-05
  - DAIRY: 2013-01..2013-10
  - FROZEN FOODS: 2013-01..2013-02
  - HARDWARE: 2013-07, 2015-01
  - HOME AND KITCHEN I: 2013-01..2013-12, 2014-02, 2014-04..2014-06, 2014-08
  - HOME AND KITCHEN II: 2013-01..2014-11
  - HOME APPLIANCES: 2013-01..2013-02, 2014-06, 2014-11, 2015-06..2015-07, 2015-09, 2016-03
  - HOME CARE: 2013-01..2013-12, 2014-02, 2014-04..2014-06, 2014-08, 2015-01..2015-04
  - LADIESWEAR: 2013-01..2013-12, 2014-02, 2014-04..2014-06, 2014-08, 2015-01..2015-05
  - LAWN AND GARDEN: 2013-01..2013-05, 2013-07..2013-11
  - LINGERIE: 2016-01, 2016-03
  - MAGAZINES: 2013-01..2013-12, 2014-02, 2014-04..2014-06, 2014-08, 2015-01..2015-03
  - PERSONAL CARE: 2013-10
  - PET SUPPLIES: 2013-01..2013-12, 2014-02, 2014-04..2014-06, 2014-08, 2015-01..2015-05
  - PLAYERS AND ELECTRONICS: 2013-01..2013-12, 2014-02, 2014-04..2014-06, 2014-08, 2015-01..2015-05
  - POULTRY: 2013-01..2013-10
  - PRODUCE: 2013-01..2013-12, 2014-02, 2014-04..2014-06, 2014-08, 2015-01..2015-05
  - SCHOOL AND OFFICE SUPPLIES: 2013-01..2013-12, 2014-02, 2014-04..2014-06, 2014-08, 2015-01..2015-05

  The same blocks (2013, 2014-02, 2014-04..2014-06, 2014-08, 2015-01..2015-05) recur across many families: non-food families are exactly zero there, PRODUCE is near zero and BEVERAGES drops by roughly half. This pattern is consistent with families not being recorded in those months rather than with demand; the step changes in the total daily sales figure coincide with these blocks. DAIRY and POULTRY instead show a single level shift (about x2) from November 2013. Isolated flagged months of small families (e.g. HARDWARE, LINGERIE, HOME APPLIANCES) look like ordinary volatility.

  Families with no flagged month: AUTOMOTIVE, BEAUTY, BREAD/BAKERY, CLEANING, DELI, EGGS, GROCERY I, GROCERY II, LIQUOR,WINE,BEER, MEATS, PREPARED FOODS, SEAFOOD (BOOKS is all zero).
- **Pre-opening zeros inflate zero shares**: every family has at least 10.5% zero days on all rows, but this falls to 0.6% after removing pre-opening rows. The subset rule '< 5% zero days' must be computed after opening.
- **Temporary store closures**: 4 whole-store zero stretches after opening (store 12 2015-03-30 to 2015-05-28 (60 d), store 14 2014-08-04 to 2014-09-10 (38 d), store 24 2014-04-14 to 2014-07-23 (101 d), store 30 2013-07-08 to 2013-07-30 (23 d)).
- **Families sold by weight**: more than half of positive rows are fractional for FROZEN FOODS, SEAFOOD, PREPARED FOODS, DELI, PRODUCE, POULTRY, MEATS; sales are not always unit counts.
- **Promotions are not recorded before 2014-04-01**: onpromotion is 0 on every 2013 row, so a zero there means 'not recorded', not 'no promotion'.
- **Holiday dates are not unique**: 38 extra rows share a date (7 even share date and locale_name); a direct join on date duplicates sales rows.
- **Transactions missing in early January 2016**: store-days with sales but no transactions are concentrated on {'2013-06-19': 4, '2016-01-02': 17, '2016-01-03': 53, '2016-01-04': 39}.
- **Never-selling pairs**: 98 store x family pairs sell nothing in TRAIN after the store opened (the family is not stocked there).

## 4. Proposed cleaning plan (NOT implemented)

| Issue | Proposed treatment | Rationale |
|---|---|---|
| December 25 absent | Reindex a full daily calendar; insert Dec 25 with sales = 0 and `is_closed = 1`; exclude from metrics. | Models need a regular daily grid; the store is closed, so 0 is the true value but should not be scored. |
| January 1 near zero | Keep values; add `is_new_year` flag; report metrics with and without it. | Real closures/short openings; a flag lets models learn it. |
| Pre-opening zeros | Mark rows before each store's first sale with `is_open = 0`; exclude them from training targets, scaling statistics and metrics. | They are not demand; they bias zero shares, means and scalers. |
| Stores [52] (no TRAIN sales) | Exclude from the subset candidates. | No training history. |
| Temporary closures (> 14 zero days) | Flag `is_closed = 1` on those stretches; exclude from targets and metrics, do not impute. | They are not demand; imputing would invent data. |
| Almost-always-zero families | Exclude from the subset (already implied by the '< 5% zero days' rule). | Intermittent demand needs different models and metrics. |
| Never-selling store x family pairs | Drop from the series universe. | No signal; they would only add zero targets. |
| Promotions not recorded before 2014-04-01 | Add `promo_recorded = 0` before that date, or start the promotion feature there. | Prevents the model from reading 'no record' as 'no promotion'. |
| Family-wide recording gaps / level shifts | Flag the affected (family, month) blocks with `is_unrecorded = 1`; exclude them from targets, scalers and metrics; prefer subset families with no flagged month after a common start date, or start the training window after the last flagged block. To be decided before subset selection. | Training on unrecorded zeros would teach the model false collapses in demand. |
| Fractional sales (by weight) | Keep as float; no rounding; use `log1p` on the target. | Sales are kg for some families; rounding would distort them. |
| Skewed sales | `log1p` target transform, scaler fitted on TRAIN only. | Stabilises the loss across stores and families. |
| Oil gaps and NaN first row | Reindex to daily, forward-fill only; fill the leading NaN with the first observed TRAIN value (2013-01-02) and record it; use lagged values only. | ffill keeps causality; one leading value is the minimum non-causal compromise (alternative: drop 2013-01-01 from features). |
| Holiday dates not unique | Aggregate holidays to one row per (date, scope) with boolean flags before joining. | Avoids duplicated sales rows on join. |
| Transferred holidays | Use the 'Transfer' row as the celebrated day; treat transferred=True rows as normal days. | Matches the dataset documentation. |
| Transactions gap (Jan 2016) | Do not use transactions as a model input, or use only lagged values with a missing-indicator. | The gap and the lag-only rule make it a weak feature. |

## 5. Figures

- `results/figures/audit_total_daily_sales_train.png`: total sales trend upward over TRAIN with a December peak and a near-zero January 1 each year; the block-wise jumps in 2014 and the low level in early 2015 coincide with the family recording gaps listed above.
- `results/figures/audit_weekday_profile_train.png`: mean daily totals are highest on Saturday and Sunday (681,402 and 730,385) and lowest on Thursday (443,853).
- `results/figures/audit_zero_share_by_family_train.png`: zero shares differ widely by family, and removing pre-opening rows lowers every bar.
- `results/figures/audit_store_first_sale_dates.png`: most stores first sell on 2013-01-02, the first day after the January 1 closure; 7 stores start later in TRAIN.
- `results/figures/audit_promo_share_by_year_train.png`: the share of rows on promotion is zero in 2013 and rises in later years.
