# Compute budget

Compute time of every registered run (`results/runs/runs.csv`), including
repeated runs. Training covers fitting (with early stopping on validation,
or a fixed number of epochs for the final refit); inference covers the
forecasts of every evaluation origin; the total also includes scoring.

## Models of the final set (validation)

Current runs and earlier runs of the same models (superseded).

| model | runs | training (min) | inference (min) | total (min) |
|---|---|---|---|---|
| gru | 38 | 47.74 | 7.76 | 55.98 |
| lgbm | 22 | 16.78 | 4.57 | 21.63 |
| transformer | 10 | 15.81 | 2.16 | 18.1 |
| naive_mean4w | 2 | 0.0 | 0.09 | 0.11 |
| naive_lag7 | 2 | 0.0 | 0.06 | 0.08 |
| naive_lag364 | 2 | 0.0 | 0.06 | 0.08 |

Subtotal: 96.0 minutes (1.60 hours) over 76 runs.

## Final refit and test evaluation

| model | runs | training (min) | inference (min) | total (min) |
|---|---|---|---|---|
| gru | 9 | 7.57 | 1.39 | 9.05 |
| transformer | 6 | 3.83 | 0.89 | 4.78 |
| lgbm | 3 | 0.9 | 0.45 | 1.38 |
| naive_mean4w | 2 | 0.0 | 0.07 | 0.09 |
| naive_lag7 | 2 | 0.0 | 0.05 | 0.07 |
| naive_lag364 | 2 | 0.0 | 0.05 | 0.07 |

Subtotal: 15.4 minutes (0.26 hours) over 24 runs.

## Models tried during development and dropped

| model | runs | training (min) | inference (min) | total (min) |
|---|---|---|---|---|
| tcn | 2 | 0.88 | 0.35 | 1.25 |
| mlp | 2 | 0.61 | 0.34 | 0.97 |

Subtotal: 2.2 minutes (0.04 hours) over 4 runs.

**Total: 113.6 minutes (1.89 hours) over 104 runs.**
