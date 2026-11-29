# Feature ablation: notes

Validation origins only (248 daily origins, 2016-03-31 ... 2016-12-03). Every
model keeps its frozen settings (`configs/final/`). Score = mean validation
WAPE over h = 7, 14, 28 days, mean and sample standard deviation over seeds 42,
123 and 2026. Sources: `results/ablation/ablation_val.csv`,
`results/ablation/ablation_slices_val.csv`, `results/ablation/ablation_decision.yaml`,
`results/figures/ablation_val.png`, `results/figures/ablation_by_horizon_val.png`.
Rules: `docs/forecasting/protocol.md`, "Ablation (pre-registered)".

| GRU variant | change | score (std) | vs A | vs B |
|---|---|---|---|---|
| A | sales history + calendar | 0.1162 (0.0006) | 0 | +0.0021 |
| A_promo | A + promotions | 0.1143 (0.0002) | -0.0019 | +0.0003 |
| A_hol | A + holidays and events | 0.1154 (0.0008) | -0.0008 | +0.0013 |
| B | A + holidays, events, promotions | 0.1141 (0.0020) | -0.0021 | 0 |
| B_oil | B + oil (past only) | 0.1144 (0.0018) | -0.0017 | +0.0004 |
| B_trans | B + transactions (past only) | 0.1138 (0.0014) | -0.0024 | -0.0003 |
| C | B + oil + transactions | 0.1139 (0.0007) | -0.0023 | -0.0002 |
| B_no_promo_flag | B - `promo_recorded` | 0.1128 (0.0017) | -0.0034 | -0.0012 |
| B_national_hol | B - local and any-scope holidays | 0.1125 (0.0011) | -0.0037 | -0.0016 |

LightGBM: A 0.1156 (0.0003), B 0.1154 (0.0024), C 0.1154 (0.0024).

**Outcome of the pre-registered rule.** No GRU variant beats B by more than
2 x the larger of the two seed standard deviations: the closest,
`B_national_hol`, is 0.0016 lower, against a margin of 0.0040 (2 x 0.0020, the
standard deviation of B). Group B stays the final feature set and
`configs/final/` is unchanged. Differences between B and its one-variable
variants (at most 0.0016) are all smaller than this margin; they are not
evidence of a difference, and the ordering among them may change with other
seeds. The GRU on B scored 0.1141 here and 0.1138 in the stability runs with the
same settings and seeds. This difference is the run-to-run variation of
training on the GPU.

**Promotions.** Adding promotions to A is associated with lower error:
A_promo scores 0.0019 below A, more than twice the larger seed standard
deviation (0.0006), and it is the most stable variant (std 0.0002). Between A
and A_promo the gain is largest at h = 28 days (WAPE 0.1172 -> 0.1139).
Missingness: `onpromotion` was not recorded before 2014-04-01, which is
22,700 training rows (flag `promo_recorded = 0`) and no validation row. Removing
the flag (`B_no_promo_flag`) gives a slightly lower mean score (-0.0012),
within the seed spread. The flag is constant on the validation origins, so it
can only change what the model learns from the early training years. On this
data it is not associated with lower validation error. Promotion days are 38%
of the open training rows but 86% of the open validation rows. For the GRU on
group A, error is higher on target days without a promotion (WAPE 0.1224 at
h = 7 days) than on promotion days (0.1140). With the promotion features
(group B) the two are close (0.1117 and 0.1138). These figures describe
where the model errs and do not measure an effect of promotions on sales.

**Holidays and events.** Over all days, the holiday and event features make
little difference: A_hol is 0.0008 below A (margin 0.0016), and adding them
to A_promo (= B) lowers the score by 0.0002. The gain is concentrated on the
few target days that are a day-off holiday or an event (630 scored rows at
h = 7 days, 925 at h = 28, out of about 12,400). On these days the GRU's WAPE
is 0.1772 with group A and 0.1376 with group B at h = 7 days, and 0.2224 vs
0.1696 at h = 28 days. On the other days the two groups are within 0.0019.
The holiday features are therefore associated with lower error on holiday
and event days specifically. Join choice: national holidays apply to every
store, local holidays only to the store's city, and regional holidays never
apply to the 10 selected stores (that flag is left out of every group).
Keeping national holidays only (`B_national_hol`, which also removes the
any-scope flag built from all scopes) gives the lowest mean score of all
variants (-0.0016 vs B), within the seed spread. With 51 local-holiday
store-days in the training period and 16 in validation, the local join has
too few cases to show a measurable gain on these stores.

**Oil.** Adding the daily oil price (past values only, forward-filled from
the last published price, no missing value after filling) is not associated
with lower error: B_oil is 0.0004 above B, within the seed spread, and its
min-max range over seeds (0.0036) is as wide as that of B. Oil is one national series
shared by every store and family, and it changes slowly within a 56-day
window. It adds no series-specific information beyond the sales history.

**Transactions.** Adding store transactions (past values only, with a
missing-value indicator) is not associated with a measurable change:
B_trans is 0.0003 below B and C (oil + transactions) 0.0002 below, both within
the seed spread. Missingness: transactions are absent on 2016-01-02 ... 2016-01-04
for the selected stores, which is 20 open store-days (100 series-days) in the
training period. No open validation day is missing. The indicator is
therefore active only during training. Its effect cannot be separated on the
validation origins, and the gap is too short to have a visible influence.
For LightGBM, group C gives exactly the same predictions as group B on every
seed. Its window features read the sales history and the known-in-advance
covariates of the target day, but no past-only covariate, so oil and
transactions never reach the model. The LightGBM C run gives no information
about these two covariates.

**Model families.** For LightGBM the groups barely differ (A 0.1156 vs B
0.1154), with a larger seed spread on B (0.0024). The GRU shows a clearer gain
from A to B (0.0021), mostly at h = 28 days (`results/figures/ablation_by_horizon_val.png`).
