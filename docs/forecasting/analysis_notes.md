# Model analysis: notes

Analysis of the stored forecasts of the single test evaluation (200 daily
origins, 2016-12-31 ... 2017-07-18; targets 2017-01-01 ... 2017-08-15) and,
for two questions, of the validation forecasts (248 origins, targets
2016-04-01 ... 2016-12-31). No model, setting, feature or protocol was changed
after the test evaluation, and no model was fitted or run for this analysis.
Code: `src/analysis/diagnostics.py`, `src/analysis/figures.py`,
the `analysis` command; settings: `configs/analysis.yaml`; tables:
`results/analysis/`; figures: `results/figures/analysis_*.png`.

**Conventions.**

- **Forecast of a learned model.** The forecast of `gru_B`, `transformer_B`,
  `lgbm_B` and `gru_A` is the mean of the forecasts of its three seeds (42,
  123, 2026). The WAPE of this averaged forecast is a little lower than the
  mean of the three per-seed WAPEs reported in `docs/forecasting/test_results.md`: for
  example, `gru_B` at h = 7 days has 0.1139 vs 0.1151
  (`results/analysis/overall_test.csv` lists both).
- **Horizons.** Tables report h = 7, 14 and 28 days, and slices h = 7 and
  28 days. At horizon h, the value on target day d was forecast at origin
  d - h.
- **Bias.** Bias = sum(forecast - actual) / sum(actual), with the
  denominator of WAPE: > 0 means over-forecast and < 0 under-forecast.
- **Closed days and undefined ratios.** Only open days are scored. A ratio
  whose denominator is zero would be written as "undefined"; no slice
  below has one.
- **Wording.** Every statement describes an association between inputs and
  forecast accuracy on these periods. None is a causal effect on sales.

## What the models learn

**Representative series.** The four series are chosen on the open days of
the train period by a fixed rule:

| Role | Series | Train statistic | gru_B test WAPE h = 7 / 28 (bias h = 7) |
|---|---|---|---|
| highest total sales | store 44 GROCERY I | 10.89 M units | 0.107 / 0.109 (-0.052) |
| lowest total sales | store 37 DELI | 166,447 units | 0.125 / 0.136 (+0.033) |
| most promotion days | store 3 GROCERY I | 680 days | 0.097 / 0.097 (-0.054) |
| highest coefficient of variation of daily sales | store 46 BREAD/BAKERY | 0.431 | 0.129 / 0.128 (-0.074) |

A series already taken is skipped for the next role.
`analysis_actual_vs_pred_{store}_{family}.png` shows the actuals and the
forecasts of `gru_B`, `transformer_B`, `lgbm_B` and `naive_mean4w` at
h = 7, 14 and 28 days, with closed days shaded.

- The three learned models follow the weekly cycle (the weekend peak and
  the mid-week low) at every horizon, and their curves are close to each
  other. `naive_mean4w` repeats the average week of the last four weeks.
  It overshoots after the December peak (January 2017), where it averages
  the Christmas weeks.
- For store 44, the learned forecasts are nearly as accurate at h = 28
  days as at h = 7 (WAPE 0.109 vs 0.107). The models rely mostly on the
  weekly pattern and the level, which change little over four weeks. The
  sales of the last days before the origin add little.
- The low-volume DELI series is the only one of the four that the main
  model over-forecasts (bias +0.033).

**Forecast paths.** `analysis_fan.png` shows store 44 GROCERY I from the
first, middle and last test origins (2016-12-31, 2017-04-10, 2017-07-18). The
learned models produce a smooth weekly pattern over all 28 days. At the
first origin, `naive_mean4w` copies the Christmas level into January, while
the learned models start from a lower, closer level. None of the forecasts
anticipates the 2017-04-01 peak in the history of the middle panel. That peak
is a single unusual day; see "Where they fail".

**Errors by family, store and weekday.** WAPE by family and model is in
`analysis_wape_heatmap_family.png` and `errors_by_family_test.csv`.

- **Family.** At h = 7 days, BREAD/BAKERY has the lowest learned-model
  WAPE (0.104-0.107) and MEATS the highest for the networks (`gru_B` 0.126,
  `transformer_B` 0.131). LightGBM is lowest on MEATS (0.116).
- **Store.** The store heatmap (`analysis_wape_heatmap_store.png`,
  `errors_by_store_test.csv`, with city and store type) shows that four
  Quito type-A stores carry the highest errors. Store 46 has `gru_B` WAPE
  0.142 and `lgbm_B` 0.163 at h = 7, then come stores 45 and 47.
  LightGBM is lowest on stores 3, 11, 37 and 51 (0.092-0.096 at h = 7).
- **Weekday.** By target weekday (`analysis_wape_by_weekday.png`), `gru_B`
  WAPE at h = 7 is highest on Monday and Sunday (0.130) and lowest on
  Wednesday and Thursday (0.097). `naive_lag7` has its highest WAPE on
  Mondays (0.231).

**Bias.** See `analysis_bias_by_family_store.png`.

- **Learned models.** On the test origins every learned model
  under-forecasts on average: bias -0.054 to -0.064 for the group B models
  and -0.049 to -0.055 for `gru_A`, at h = 7, 14 and 28 days
  (`overall_test.csv`). By family, the under-forecast is largest for
  GROCERY I (-0.072 for `gru_B` at h = 7) and CLEANING (-0.062), and close
  to zero for DELI (0.000). By store, it is largest for stores 46 (-0.103),
  47 (-0.085) and 45 (-0.078).
- **Baselines.** Both baselines that copy recent weeks are slightly over
  on average (+0.011 to +0.031).
- **Level.** In 2017 the subset sells 8% to 20% more per open day than in
  the same month of 2016, except April (`subset_year_on_year_level.csv`).
  The learned models were refitted on data up to 2016-12-31. Their
  forecasts stay closer to the earlier level than the recent weeks
  do. This is consistent with the pattern above, but not shown to be its
  source.

## Where they fail

**Largest errors.** `largest_errors_gru_B_h7_test.csv` lists the 10 largest
absolute errors of `gru_B` at h = 7 days, each with its date, series,
actual, forecast and holiday / promotion flags.

- **Where they fall.** All 10 are GROCERY I in Quito type-A stores (44, 45,
  46, 47). There are 7 under-forecasts and 3 over-forecasts.
- **Categories.** Rule, in order: closure neighbour, then holiday, then
  spike or drop (actual at least 1.5 times, or at most 1/1.5 of, the
  centred 29-day median of the series), then other. The result is 4
  holiday (2017-05-01 in stores 45, 46 and 47; 2017-05-26 in store 46),
  4 spike or drop and 2 other.
- **Election weekend.** Five of the 10 fall on 2017-04-01 ... 04-03 or
  2017-04-17. Saturday 2017-04-01 was a peak in stores 44 and 46 (actual
  about 24,000 units vs forecasts near 17,500). The national presidential
  run-off was held on 2017-04-02; it has no entry in `holidays_events.csv`.
- **Near-closure.** On 2017-04-03, store 45 sold 731 units of GROCERY I
  (forecast 12,444) and registered 292 transactions, against about 3,700 on
  the surrounding days. This is a near-closure of the whole store that the
  closure rule (zero sales) does not mark. Two weeks later, the forecast for
  2017-04-17 made at origin 2017-04-10 (whose input window contains these
  days) over-forecasts the same series by 9,500 units. This coincides with
  the unusual days entering the input window; it is not shown to be caused
  by them.
- **Figure.** `analysis_failure_cases.png` shows three typical cases by a
  fixed rule: the largest over-forecast (store 45, 2017-04-03, near-closure),
  the largest under-forecast (store 46, 2017-05-01, holiday) and the largest
  error of a further category (store 45, 2017-04-17, other).

**Over- and under-forecasting.**

- **Under-forecasting.** It dominates on national holidays with high
  sales (2017-05-01, 2017-05-26) and on the Quito type-A stores overall.
- **Over-forecasting.** It occurs after unusual low days (2017-04-03,
  2017-04-17) and on Good Friday (2017-04-14; bias +0.099 for `gru_B` at
  h = 7).

## Holidays and promotions

**Holiday and event days.** Episodes are runs of consecutive dates with a
national day-off holiday or an event; local holidays enter the day-type
slice only. In the test period they are:

- 2017-01-02 (not a target day at h = 7 or 28 days);
- Carnaval, 2017-02-27 ... 28;
- Good Friday, 2017-04-14;
- 2017-05-01;
- 2017-05-13 ... 14 (the day before Mother's Day, and Mother's Day);
- 2017-05-26, the transferred holiday of 2017-05-24;
- 2017-08-11, the transferred holiday of 2017-08-10 (a target day at
  h = 28 only).

`analysis_holidays.png` plots the total sales of the 50 series around each
episode, with `gru_B` and `gru_A` at h = 7 and 28 days.

**Day types** (`errors_by_day_type_test.csv`). The 370 scored rows on
holiday or event days at h = 7 days (any scope) are the hardest:

- `gru_B` WAPE 0.187 vs 0.111 on other days. Every learned model has bias
  -0.12 to -0.14 on these days.
- `naive_lag7` (0.313) and `naive_mean4w` (0.293) roughly double their
  other-day error.
- At h = 28 days the gaps are similar (`gru_B` 0.173 vs 0.113).

**Episodes** (`errors_by_holiday_episode_test.csv`, h = 7, `gru_B` WAPE /
bias):

| Episode | gru_B WAPE / bias | Comparison |
|---|---|---|
| Carnaval | 0.224 / -0.131 | `gru_A` 0.338 |
| Good Friday | 0.148 / +0.099 | `lgbm_B` 0.098 |
| 2017-05-01 | 0.270 / -0.270 | all learned models -0.27 to -0.34; baselines 0.48-0.50 |
| 2017-05-13 ... 14 | 0.123 | |
| 2017-05-26 | 0.178 / -0.174 | `lgbm_B` 0.121 |

On 2017-08-11 at h = 28 days, `gru_B` has WAPE 0.077. The holiday covariates
are associated with lower error on these days: group B has a lower WAPE
than group A on every episode, by a small margin on Good Friday (0.148 vs
0.154).

**Promotion shares** (`promotion_share_by_period.csv`). The share of open
series-days with a promotion is 0.380 in train (0.616 counting only days
after 2014-04-01, when promotions were recorded), 0.863 in validation and
0.847 in test. By family, MEATS is the exception in test (0.411); the other
four families range from 0.859 to 0.997. The large shift is between the train
period and the two later periods, not between validation and test.

**Promotion and non-promotion days** (`errors_by_promotion_test.csv`).
Every learned model has a lower WAPE on target days without a promotion
than on promotion days (`gru_B` 0.102 vs 0.114 at h = 7). Promotion days
carry the under-forecast (bias -0.06), while non-promotion days are close
to zero bias. 78% of the non-promotion target days are MEATS, the family
whose sales grew least from January-July 2016 to January-July 2017 (+5%,
against +8% to +16% for the other four). So this comparison mixes the
promotion flag with the family mix, and does not isolate promotions.

**Group A vs group B of the GRU** (`history_vs_group_b_slices.csv`,
`analysis_promotions.png`). The validation gain of group B (promotions and
holidays) does not show on the test origins overall: h = 7 days 0.1148 (A)
vs 0.1139 (B); h = 28 days 0.1143 vs 0.1155. The slices describe where the
two differ:

- **Holiday or event days.** B is lower on both periods: validation
  0.135 vs 0.177 at h = 7; test 0.187 vs 0.265 at h = 7 and 0.173 vs 0.245
  at h = 28.
- **Days without a promotion.** On validation, B was clearly lower (0.110
  vs 0.121 at h = 7; 0.115 vs 0.128 at h = 28). On test the two are equal
  at h = 7 (0.102 vs 0.103) and close at h = 28.
- **Other days** (no holiday or event, 96% of the test rows). The two were
  equal on validation (0.109 vs 0.109 at h = 7), and B is higher on test
  (0.111 vs 0.108 at h = 7; 0.113 vs 0.108 at h = 28). B also has a more
  negative bias there (-0.058 vs -0.050 at h = 7).

On test, the holiday advantage of B is offset by a slightly higher error on
the ordinary days. Two differences between the test runs must be kept in mind
when reading this:

- the refit lengths differ (`gru_A` 12 epochs, `gru_B` 8 epochs, each the
  median best epoch of its own validation runs);
- the seed spread of `gru_B` on test (std 0.0045-0.0054 WAPE) is larger
  than the whole A-B difference.

## External features

Summary of `docs/forecasting/ablation_notes.md` (validation, GRU, mean over three seeds),
with the test check:

- **Promotions** (`onpromotion`, known in advance). On validation, adding
  them to group A is associated with lower error (-0.0019, more than twice
  the seed spread). On test, group B and group A are within the seed spread
  overall. The promotion feature's validation gain on non-promotion days
  does not reappear.
- **Missingness of promotions.** Promotions are not recorded before
  2014-04-01 (22,700 training rows); the flag `promo_recorded` marks them.
  Removing the flag is not associated with a measurable difference on
  validation. The flag is constant on validation and test, so it can only
  affect what the model learns from the early years.
- **Holidays and events** (national, local and any-scope day-off flags,
  events, work days). On validation they are associated with lower error on
  holiday or event days (0.135 vs 0.177 at h = 7) and with little change on
  other days. The same holds on test: 0.187 vs 0.265 at h = 7.
- **Join scope of holidays.** National holidays apply to every store and
  local holidays to the store's city. Regional holidays never apply to the
  10 stores. Keeping national holidays only gave the lowest validation score
  of all variants, within the seed spread. With 16 local-holiday store-days
  in validation and 4 in test, the local join has too few cases to measure.
- **Oil** (past values only, forward-filled). Not associated with lower
  validation error (+0.0004 vs B, within the spread). It is not part of the
  final models, so there is no test check.
- **Transactions** (past values only, with a missing-value indicator). Not
  associated with a measurable change (-0.0003 vs B). The indicator is active
  only on 2016-01-02 ... 04 in train, so missingness plays no role on
  validation or test.
- **Weather and price.** Not used: there is no price column in the dataset,
  and no weather data was added.

## Residual seasonality

**Autocorrelation.** `analysis_residual_acf.png` and
`residual_acf_gru_B_h7_test.csv` show the autocorrelation of `gru_B`
residuals at h = 7 days, computed on the family total over the 10 stores
(one series of 200 target days per family). The 95% white-noise band is
+-0.139.

- **Lag 1.** All five families have positive autocorrelation, outside the
  band for CLEANING (0.227), GROCERY I (0.183) and MEATS (0.288).
  Consecutive days tend to be missed in the same direction, which matches
  the level under-forecast described above.
- **Weekly lags.** MEATS has a strong weekly component left (0.441 at lag 7
  and 0.209 at lag 14). Its weekly pattern is not fully captured; MEATS is
  also the family with the fewest promotion days. The other families have
  single lags at 5-6 and 10-12 just outside the band, and no repeated weekly
  peak.

**Weekday and day of month** (`analysis_residual_calendar.png`).

- **Weekday.** The bias of `gru_B` is negative on every weekday, most on
  Saturday (-0.083) and Friday (-0.076).
- **Day of month.** It is negative on almost every day. The day-1 bar
  (-0.182) contains 2017-04-01 and the 2017-05-01 holiday.
- **Paydays** (the 15th and the last day of the month). WAPE 0.122 vs
  0.113 on other days, and bias -0.065 vs -0.060
  (`residual_by_payday_gru_B_h7_test.csv`). The difference in bias is small
  next to the overall under-forecast, so the payday calendar flag leaves no
  large payday effect in the residuals.

**The 52-week naive forecast on test** (open question).
`analysis_seasonal_naive_by_month.png`, `seasonal_naive_by_month.csv` and
`seasonal_naive_by_reference_period.csv`, at h = 7 days.

- **Scores.** `naive_lag364` has WAPE 0.1638 (bias -0.042) on validation
  and 0.1799 (bias -0.096) on test.
- **Two features of 2016 explain its test error:**
  1. **Level.** The subset sells 8% to 20% more per open day in most months
     of 2017 than a year earlier. Copying 2016 under-forecasts: on test
     rows whose reference day is outside the earthquake weeks, bias
     -0.121, WAPE 0.168. On validation the year-on-year ratio was close to
     1 from May to October 2016 (0.955-1.029).
  2. **Earthquake weeks.** For 1,550 of the 10,000 scored test rows, the
     reference day falls in the weeks after the 2016-04-16 earthquake
     (2016-04-16 ... 05-16). There, WAPE is 0.246 and the bias +0.039: the
     forecast copies unusual post-earthquake days. April 2017 has the
     highest monthly WAPE of the lag-364 forecast (0.241), and the only
     positive monthly bias (+0.064).
- **Comparison.** `naive_lag7` copies the last week. It follows the level
  and has a bias of about +0.01 on test.

**The validation profile over horizons** (open question).
`analysis_val_horizon_profile.png`, `val_wape_by_horizon_earthquake.csv`.

- **Shape.** On validation, all models have a bump at h = 15-18 days and a
  dip from h = 19 to 22 (for example `gru_B` 0.1134 at h = 14, 0.1160 at
  h = 17, 0.1074 at h = 22). `naive_mean4w` jumps at h = 15.
- **Without the earthquake weeks.** When the target days 2016-04-16 ...
  05-16 are left out, the bump and the dip disappear. `gru_B` WAPE then
  rises steadily from 0.0992 at h = 1 to 0.1113 at h = 28, and the other
  models behave the same.
- **Source of the shape.** The validation origins start on 2016-03-31, so
  some of the forecasts made before the earthquake land on post-earthquake
  days. How many do, and on which of those days, depends on h. With only
  16 pre-earthquake origins, this is enough to shape the whole curve. The
  shape is therefore a property of the validation calendar, not of the
  horizon.
- **Test.** The test curve (`results/figures/test_wape_by_horizon.png`)
  has no such feature for the learned models.

## Limitations

- **Dataset.** The data limits what the results can show:
  - **Subset.** 50 series: 10 stores, with at most 5 per city, and 5
    families chosen on the train period (decisions D1/D2). Results do not
    describe the full set of 54 stores and 33 families.
  - **Excluded families.** BEVERAGES, PRODUCE and DAIRY, among the top-5
    families by volume, are excluded because of recording gaps and level
    shifts in 2013-2015.
  - **No price.** The dataset has no price column, and no weather was added.
  - **Promotions.** `onpromotion` is a count of promoted items with no
    depth or type. It was not recorded before 2014-04-01, and its share
    jumps from 38% of train days to 85-86% of validation and test days.
    The models learn the promotion relation mostly from a regime unlike the
    one they forecast.
  - **Unmarked events.** Some events are absent from the holiday file (the
    2017-04-02 run-off) or unmarked as closures (store 45 on 2017-04-03,
    292 transactions).
  - **Earthquake.** The 2016-04-16 earthquake is a one-off shock inside
    the validation period. It shapes the validation scores and the
    52-week naive forecast on test.
- **Model.** The learned models share three weaknesses:
  - **Under-forecast.** They under-forecast by about 6% on test, larger
    for the growing Quito type-A stores. They are refitted once on data up
    to 2016-12-31 and never updated during the 7.5 test months.
  - **Holidays.** Errors on high-sales holidays stay large (`gru_B` WAPE
    0.27 on 2017-05-01).
  - **MEATS.** It keeps a weekly pattern in its residuals.
  - **Point forecasts only.** No prediction interval is produced.
- **Protocol.** The evaluation design limits how far the scores
  generalise:
  - **One test period.** A single test period of 7.5 months, with
    overlapping daily origins: 200 origins, not 200 independent samples.
  - **Seed spread.** Three seeds per model. The seed spread of the GRU on
    test (std up to 0.0054 WAPE) is as large as the differences between the
    GRU, the Transformer and group A. MPS training is not bit-reproducible
    (a repeated GRU run on validation gave 0.1119 vs 0.1117).
  - **Optimistic validation scores.** Validation scores were used for early
    stopping and selection, so they are slightly optimistic.
  - **Refit lengths.** The test refit length is the median best
    validation epoch, and it differs between `gru_A` (12) and `gru_B` (8).
  - **Seed-averaged forecasts.** The analysis averages the seed forecasts,
    which slightly lowers WAPE compared with the reported per-seed scores.

## Recommendations for improvement

These are suggestions for future work. None was applied to the evaluated
models.

1. **Level adaptation.** Refit the models at regular intervals during the
   test period (for example monthly, on data up to each refit date), or
   add a short-window level input (mean of the last 7 or 14 days relative
   to the 56-day window). Either could address the systematic
   under-forecast in a growing period.
2. **Richer holiday features.** Add days-to and days-from each holiday,
   and a per-holiday identifier, so that the models can tell high-sales
   holidays (May 1) from low-sales ones (Good Friday). Add national
   elections from a public calendar, with source and join documented.
3. **Anomalies in the inputs.** Mark store-days with unusually low
   transactions as partial closures in the input window (past-only, so
   without leakage), so that a near-zero day does not distort the next
   forecasts.
4. **MEATS.** Give its weekly profile more capacity: per-family output
   heads, or a family-specific weekday embedding.
5. **Promotions.** Use promotion intensity relative to the series' usual
   level rather than the raw count, and train on a period whose promotion
   share is closer to the forecast period.
6. **Evaluation.** Add more seeds, or report seed ensembles as the main
   forecast; it lowers the variance seen on test. Use a second, later test
   window if data allowed.
