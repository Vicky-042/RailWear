# RailWear: Railway Wheel Wear Prediction

A machine-learning prototype that estimates how many more kilometres a railway wheel can run before it reaches a modeled wear limit, using inspection measurements such as flange thickness, hollow wear, and tread diameter.

> **Note:** The data is **synthetic**. Results show how well the models fit simulated labels, not real-world accuracy, railway standards, or maintenance guidance.

## Why this project

Railway wheels wear down gradually, and inspection data can show when a wheel is approaching its limit. Predicting remaining life helps plan maintenance before a wheel becomes a problem. I built this to practice a complete predictive-maintenance workflow: data generation, wheel-grouped validation, tuning, and honest evaluation.

## Results

Test set: 60 wheels (720 records) the models never saw during training or tuning.

| Model | MAE (km) | RMSE (km) | R² |
|---|---:|---:|---:|
| Median dummy (reference) | 8,993 | 21,701 | -0.207 |
| Random Forest | 1,137 | 3,301 | 0.972 |
| **Tuned XGBoost** | **1,043** | **2,996** | **0.977** |

Tuned XGBoost cut MAE by 8.3% versus Random Forest. Flange thickness and hollow wear were the most important features, which reflects the simulator's rules rather than a causal finding.

## Approach

- **Data:** 3,600 inspections across 300 simulated wheels (12 inspections each, about 1.5 years of history). Features include cumulative distance, coach type, route profile, axle load, braking intensity, flange thickness and height, tread diameter, and hollow wear.
- **Leakage control:** the train/test split is by wheel, so repeated inspections of one wheel never appear on both sides.
- **Models:** a Random Forest baseline versus XGBoost tuned over 16 parameter combinations with three-fold grouped cross-validation (selected by MAE, test set untouched).
- **Preprocessing:** one-hot encoding for categorical features.

## Limitations

- Synthetic labels: the target is largely determined by flange thickness, so high scores are expected.
- About 76% of records are already past the modeled limit (0 km remaining), because the simulation has no reprofiling or replacement.
- Single train/test split and no prediction intervals.
- Real use would need genuine inspection history, maintenance records, approved service limits, and engineering review.

## Repository contents

| File | Description |
|---|---|
| `RailWear_Model_Notebook.ipynb` | Full workflow: load data, split, train, tune, evaluate |
| `synthetic_wheel_wear.csv` | Synthetic inspection dataset |
| `RailWear_Railway_Wheel_Wear_Prediction.md` | Detailed write-up with data summary and limitations |
| `requirements.txt` | Python dependencies |
| `app.py` | Streamlit Dashboard |

# DashBoard 
Streamlit: https://railwear.streamlit.app/

## How to run

```bash
git clone https://github.com/Vicky-042/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
jupyter notebook RailWear_Model_Notebook.ipynb
```

Run all cells. The notebook reads `synthetic_wheel_wear.csv` from the same folder.

## Possible next steps

- Repeat the split over several random seeds and report the spread of the metrics.
- Add prediction intervals.
- Test on real inspection data if available.

## Author

Vignesh | [GitHub](https://github.com/Vicky-042)
