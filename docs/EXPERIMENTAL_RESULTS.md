# Experimental results

Measured on 13 Dec 2026 with `scripts/run_pipeline.py` (Python 3.12.4, scikit-learn 1.10.0, XGBoost 3.4.1). Full log: `docs/run1/RUN_RECORD.md`.

## Data

- 15 districts, seasons 2018-19 and 2019-20: 30 fused field-seasons
- 1,738 satellite rows; 631 same-day rows merged; 1,107 observations used
- 15 field-seasons had imagery but no yield and were excluded
- Yield unit: t/ha (min 3.16, median 4.74, max 5.80)

## Field-grouped holdout (22 train, 8 test rows, 4 unseen districts)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Mean baseline | 0.625 | 0.716 | -0.456 |
| Random Forest | 0.465 | 0.538 | 0.179 |
| XGBoost | 0.411 | 0.503 | 0.280 |

## Spatio-temporal CV (10 folds)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Mean baseline | 0.531 | 0.665 | -0.307 |
| Random Forest | 0.586 | 0.712 | -0.498 |
| XGBoost | 0.542 | 0.673 | -0.339 |

## Feature sets, XGBoost, same folds (RMSE)

Satellite only 0.837, weather only 0.711, combined 0.673.

## Reading these numbers

The holdout gain rests on 8 test rows. Under the strictest validation no model meaningfully beats the mean baseline. Do not generalise beyond these districts and seasons.

