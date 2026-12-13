# RUN RECORD (generated; numbers below were measured on the supplied files)
- Generated (UTC): 2026-12-13T10:12:42+00:00
- Python 3.12.4, pandas 3.1.2, scikit-learn 1.10.0, XGBoost installed
- Satellite file: `satellite_observations.csv` SHA-256 `e6f9f1aec52f886d10191b87d80b1fe7348c5ce42048c5a35e4b17fdb7681a04`
- Context file: `yield_weather.csv` SHA-256 `4130cba1be6e42b060ecc390d9eda814231ff5542eba23e15e5b2e14d488c247`
- Fused field-seasons: 30; distinct fields: 15; distinct seasons: 2
- Yield summary (units must be documented by the team): {'min': 3.158, 'median': 4.7406, 'max': 5.8, 'n': 30, 'non_positive': 0}
- Predictors used (11): rain_mm, temp_mean_c, solar_rad_mj, ndvi_mean, ndvi_max, ndvi_min, ndvi_std, ndvi_observation_count, peak_ndvi_day, peak_ndvi_days_since_first_obs, ndvi_amplitude
- Auto-excluded as suspected target leakage: none; user-excluded: none
- Validation scheme for cross-validation: spatiotemporal (available: {'holdout': 'ok', 'field': 'ok', 'season': 'ok', 'spatiotemporal': 'ok'})

## Data-quality counts
```
{
  "context_rows_in": 30,
  "context_rows_missing_field_or_season": 0,
  "context_rows_missing_or_nonnumeric_yield": 0,
  "satellite_rows_in": 1738,
  "satellite_rows_missing_field_or_season": 0,
  "satellite_rows_invalid_date": 0,
  "satellite_rows_missing_or_nonnumeric_reflectance": 0,
  "satellite_rows_negative_reflectance": 0,
  "satellite_rows_zero_denominator": 0,
  "satellite_rows_ndvi_out_of_range": 0,
  "satellite_rows_after_forecast_cutoff": 0,
  "satellite_same_day_rows_merged": 631,
  "satellite_observations_used": 1107,
  "satellite_field_seasons_with_valid_data": 45,
  "field_seasons_with_imagery_but_no_yield_row": 15,
  "yield_rows_without_usable_imagery": 0,
  "thin_coverage_keys_excluded": 0,
  "fused_field_seasons": 30,
  "fused_field_seasons_with_fewer_than_3_observations": 0,
  "max_red_reflectance": 0.5613356617230838,
  "max_nir_reflectance": 0.5930783368369353
}
```
## Warnings
- 15 field-season(s) have imagery but no yield row and are not in the fused table.

## Single grouped holdout
| model         |    MAE |   RMSE |      R2 |   train_rows |   test_rows |   train_fields |   test_fields |   n_features |   rows_with_imputed_predictors | split               |
|:--------------|-------:|-------:|--------:|-------------:|------------:|---------------:|--------------:|-------------:|-------------------------------:|:--------------------|
| Mean baseline | 0.6252 | 0.7158 | -0.4562 |           22 |           8 |             11 |             4 |           11 |                              0 | field-group holdout |
| Random Forest | 0.4654 | 0.5376 |  0.1787 |           22 |           8 |             11 |             4 |           11 |                              0 | field-group holdout |
| XGBoost       | 0.4112 | 0.5033 |  0.2802 |           22 |           8 |             11 |             4 |           11 |                              0 | field-group holdout |

## Cross-validation (spatiotemporal)
| model         |   MAE_pooled |   RMSE_pooled |   R2_pooled |   MAE_fold_mean |   MAE_fold_sd |   folds |   rows_evaluated |   n_features | scheme         |   rows_with_imputed_predictors |
|:--------------|-------------:|--------------:|------------:|----------------:|--------------:|--------:|-----------------:|-------------:|:---------------|-------------------------------:|
| Mean baseline |       0.5305 |        0.6647 |     -0.3069 |          0.5305 |        0.2482 |      10 |               30 |           11 | spatiotemporal |                              0 |
| Random Forest |       0.586  |        0.7116 |     -0.4978 |          0.586  |        0.2517 |      10 |               30 |           11 | spatiotemporal |                              0 |
| XGBoost       |       0.5417 |        0.6727 |     -0.3385 |          0.5417 |        0.2368 |      10 |               30 |           11 | spatiotemporal |                              0 |

## Feature-set comparison (same folds)
| feature_set   | model         |   MAE_pooled |   RMSE_pooled |   R2_pooled |   MAE_fold_mean |   MAE_fold_sd |   folds |   rows_evaluated |   n_features | scheme         |   rows_with_imputed_predictors |
|:--------------|:--------------|-------------:|--------------:|------------:|----------------:|--------------:|--------:|-----------------:|-------------:|:---------------|-------------------------------:|
| satellite     | Mean baseline |       0.5305 |        0.6647 |     -0.3069 |          0.5305 |        0.2482 |      10 |               30 |            8 | spatiotemporal |                              0 |
| satellite     | Random Forest |       0.5956 |        0.7436 |     -0.6354 |          0.5956 |        0.2957 |      10 |               30 |            8 | spatiotemporal |                              0 |
| satellite     | XGBoost       |       0.6773 |        0.8373 |     -1.0736 |          0.6773 |        0.3105 |      10 |               30 |            8 | spatiotemporal |                              0 |
| weather       | Mean baseline |       0.5305 |        0.6647 |     -0.3069 |          0.5305 |        0.2482 |      10 |               30 |            3 | spatiotemporal |                              0 |
| weather       | Random Forest |       0.5783 |        0.7127 |     -0.5024 |          0.5783 |        0.2396 |      10 |               30 |            3 | spatiotemporal |                              0 |
| weather       | XGBoost       |       0.5539 |        0.7109 |     -0.4948 |          0.5539 |        0.268  |      10 |               30 |            3 | spatiotemporal |                              0 |
| combined      | Mean baseline |       0.5305 |        0.6647 |     -0.3069 |          0.5305 |        0.2482 |      10 |               30 |           11 | spatiotemporal |                              0 |
| combined      | Random Forest |       0.586  |        0.7116 |     -0.4978 |          0.586  |        0.2517 |      10 |               30 |           11 | spatiotemporal |                              0 |
| combined      | XGBoost       |       0.5417 |        0.6727 |     -0.3385 |          0.5417 |        0.2368 |      10 |               30 |           11 | spatiotemporal |                              0 |

Interpretation limits: scores describe only these files and this split design. Small samples give unstable estimates; no confidence intervals are computed.
