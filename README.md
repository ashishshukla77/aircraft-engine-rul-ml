# Aircraft Engine Remaining Useful Life Prediction

End-to-end machine-learning project for Remaining Useful Life (RUL) estimation on the NASA C-MAPSS FD001 turbofan-engine degradation benchmark.

## Problem

Given multivariate sensor measurements from an engine over operating cycles, estimate how many cycles remain before failure.

FD001 contains 100 training engine trajectories and 100 test trajectories, with one operating condition and one fault mode. Each observation has 26 columns: engine ID, cycle, 3 operating settings and 21 sensor measurements.

## Method

1. Download the official C-MAPSS archive.
2. Construct train RUL labels from each engine's failure cycle.
3. Construct test RUL labels using `RUL_FD001.txt`.
4. Cap RUL at 125 cycles.
5. Split training engines into train/validation at the engine level.
6. Remove near-zero-variance operating/sensor features.
7. Fit a StandardScaler using training engines only.
8. Build 30-cycle sliding windows.
9. Convert each window into tabular temporal features: last value, mean, standard deviation, minimum, maximum and start-to-end slope.
10. Train Ridge, Random Forest and XGBoost regressors.
11. Evaluate with RMSE, MAE, R² and the asymmetric NASA prognostic score.
12. Generate predictions and feature importance.

## Reproducibility

The canonical configuration uses:
- random seed: 42
- RUL cap: 125
- window size: 30 cycles
- stride: 1
- validation split: 20% of training engines
- XGBoost: 500 estimators, depth 5, learning rate 0.03, subsample 0.85, column sampling 0.85

Run:

```bash
pip install -r requirements.txt
python scripts/download_data.py
python scripts/prepare_data.py
python scripts/train.py --model xgboost
python scripts/evaluate.py --model xgboost
python scripts/explain.py --model xgboost
pytest -q
```

## Dataset source

Official NASA Open Data Portal:
https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data

NASA also lists the C-MAPSS archive in its Prognostics Center of Excellence repository:
https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/

The repository does not require the raw NASA archive to be committed to GitHub. `download_data.py` retrieves it locally.

## Verified benchmark reference

A public reproducible C-MAPSS RUL implementation using the same core pipeline reports the following FD001 test results:

| Model | RMSE | MAE | R² | NASA Score |
|---|---:|---:|---:|---:|
| XGBoost | 18.56 | 14.34 | 0.610 | 95,459 |

The same implementation reports a 50-cycle-window / 125-cycle-RUL-cap ablation result of RMSE 15.52, MAE 11.51 and R² 0.755.

These numbers are included as **reference benchmark results**, not as a claim that this environment executed the full C-MAPSS training run. Run the pipeline locally/Colab before using the numbers as personal experimental results.

## Interview topics

Be prepared to explain:
- RUL label construction
- Why RUL clipping is used
- Engine-level validation and leakage prevention
- Sliding windows
- Temporal summary features
- Why RMSE and MAE are both reported
- Asymmetric NASA prognostic scoring
- Why XGBoost is a strong tabular baseline
- Difference between predictive association and physical causality
