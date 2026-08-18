# Benchmark provenance

The reference FD001 values in `verified_reference_results.csv` were checked against the public repository:

https://github.com/Jiajun-H/cmaps-rul-prediction

Its published result table reports FD001 XGBoost RMSE 18.56, MAE 14.34, R² 0.610 and NASA Score 95,459. Its ablation table reports the 50-cycle/125-cap XGBoost-style ML pipeline at RMSE 15.52, MAE 11.51 and R² 0.755.

This repository is a clean, self-contained implementation of the documented ML workflow. Re-run it before claiming the exact numbers as your own experimental results.
