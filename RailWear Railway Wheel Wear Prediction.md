# RailWear: Railway Wheel Wear Prediction

**Project:** Supervised machine-learning prototype that estimates the remaining distance before a railway wheel reaches a modeled wear limit.

> **Important:** All data in this project is **synthetic**. The metrics below measure how well the models fit simulated labels. They are not real-world accuracy, railway standards, or maintenance guidance.

## Data

The project uses a reproducible synthetic dataset (`synthetic_wheel_wear.csv`) because the public datasets reviewed did not provide full-scale, wheel-linked inspection histories with remaining-life labels.

| Item | Value |
|---|---|
| Inspection records | 3,600 |
| Simulated wheels | 300 (12 inspections each) |
| Inspection dates | 1 Jan 2024 to 8 Aug 2026 |
| History per wheel | about 1.5 years (472 to 622 days, mean about 552) |
| Coach types | Passenger (1,920 rows), Freight (1,116), Metro (564) |
| Route profiles | Mixed (1,416), Flat/LowCurvature (1,260), Hilly/HighCurvature (924) |
| Missing values | None |

**Fields:** wheel ID, inspection date, inspection number, cumulative distance (km), coach type, route profile, axle load (t), braking intensity, flange thickness and height (mm), tread diameter (mm), hollow wear (mm), the target `target_remaining_life_km`, and `target_limit_component` (which profile limit is reached first).

The target and the illustrative limits are generated from invented wear rates. They exist to demonstrate a workflow only.

## Modeling and evaluation

**Task:** regression. Estimate the remaining simulated kilometres until the first modeled profile limit is reached.

**Features (9):** cumulative distance, coach type, route profile, axle load, braking intensity, flange thickness, flange height, tread diameter, hollow wear. Categorical inputs (coach type, route profile) are one-hot encoded; numeric inputs pass through unchanged. Predictions are clipped at zero.

**Split:** the data is split by `wheel_id` (`GroupShuffleSplit`, 20% test, `random_state=42`) so repeated measurements from one wheel never appear in both training and testing.

| Set | Wheels | Records |
|---|---:|---:|
| Train and tuning | 240 | 2,880 |
| Test (unseen wheels) | 60 | 720 |

**Models compared**

- **Median dummy:** predicts the training median; a reference point.
- **Random Forest baseline:** 300 trees, `min_samples_leaf=3`, `max_features=0.9`.
- **Tuned XGBoost:** 16 parameter combinations (grid over `n_estimators`, `max_depth`, `learning_rate`, `min_child_weight`), three-fold `GroupKFold` cross-validation on training wheels only, selected by MAE. The test set was not used for tuning.

**Selected XGBoost parameters:** `n_estimators=200`, `max_depth=3`, `learning_rate=0.07`, `min_child_weight=3`, `subsample=0.85`, `colsample_bytree=0.9`, `reg_lambda=1.0`. Best grouped cross-validation MAE: **1,093 km**.

### Test results (60 unseen wheels, 720 records)

| Model | MAE (km) | RMSE (km) | R² |
|---|---:|---:|---:|
| Median dummy | 8,993 | 21,701 | -0.207 |
| Random Forest | 1,137 | 3,301 | 0.972 |
| **Tuned XGBoost** | **1,043** | **2,996** | **0.977** |

Tuned XGBoost reduced test MAE by **8.3%** compared with Random Forest on this synthetic split. R² is a fit score, not a percentage accuracy.

### Feature importance (fitted XGBoost)

Flange thickness (about 0.48) and hollow wear (about 0.26) were the two most important features. Coach type, route profile, braking intensity, and axle load contributed smaller shares. This reflects the simulator's label-generation rules and is **not** a causal finding.

## Limitations

- **Synthetic labels.** High scores show the models can recover the simulator's rules, not that they would work on real wheels. The limit component is flange thickness in 3,597 of 3,600 rows, so the target is largely determined by one input feature.
- **Many labels are zero.** About 76% of records have a remaining life of 0 km, meaning the wheel is already past its modeled limit. The simulation does not reprofile or replace wheels. Much of the task is therefore recognizing wheels past the limit, and the MAE is dominated by the smaller share of records with remaining life above zero.
- **Single split.** Results come from one wheel-grouped train/test split. Repeating with several seeds or nested cross-validation would show how stable the metrics are.
- **No uncertainty estimates.** Predictions are point estimates without intervals.
- **No real-world factors.** Maintenance and reprofiling events, approved service limits, and real usage patterns are not modeled.

**Before any operational use,** the approach would need validated longitudinal inspection records, persistent wheel IDs, usage and maintenance history, approved service limits, time-aware and group-aware testing, uncertainty analysis, and engineering review.

## Conclusion

The project demonstrates a full workflow: synthetic data generation, preprocessing, wheel-grouped validation, hyperparameter tuning, and comparison against a naive baseline and a Random Forest. Tuned XGBoost performed best on the held-out wheels, within the limits described above.

## Run

1. Place this note, `RailWear_Model_Notebook.ipynb`, and `synthetic_wheel_wear.csv` in the same folder.
2. Install dependencies: `pip install numpy pandas scikit-learn matplotlib xgboost`.
3. Open the notebook and run all cells. It reads the CSV from the same folder. Small numerical differences may appear with other library versions.
