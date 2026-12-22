# Store Sales – Time Series Forecasting

Forecasting daily sales for **1,782 time series** (54 stores × 33 product families) at Corporación Favorita, an Ecuadorian grocery chain, over a 16-day horizon using a single global gradient-boosting model ([Kaggle: Store Sales – Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)).

## Results

| Metric | Value |
| :--- | :--- |
| **Evaluation Metric** | RMSLE (Root Mean Squared Logarithmic Error — lower is better) |
| **Public Score** | **0.41365** |
| **Leaderboard Rank** | **862 / 1338** |

## Problem Overview

- **Training period:** `2013-01-01` to `2017-08-15` (3,000,888 rows)
- **Test period:** `2017-08-16` to `2017-08-31` (16 days, 28,512 rows)
- **Key challenges:** Strong weekly seasonality, paydays, national/local holidays, promotional effects, oil-price shocks, historical anomalies (including the April 2016 earthquake), and a notable share of inactive (zero-sales) series in recent weeks.

## Approach: Global "Forecast Origin" Design

Instead of fitting 1,782 separate local models, the solution uses a **global tabular forecasting** architecture modeled after winning retail-forecasting pipelines:

1. **Forecast Origins:** Constructs historical cut-off dates (**origins**) aligned to the same weekday as the real test origin. For each origin, features are computed strictly from information available up to that point:
   - Rolling sales averages across multiple windows
   - Same-weekday historical averages
   - Zero-sales streak indicators
   - Store- and family-level trends
   - Planned promotions, holiday calendars, and oil prices
2. **Direct Multi-Horizon Learning:** Predicts sales **1 to 16 days ahead** simultaneously using a single `HistGradientBoostingRegressor` (scikit-learn), allowing the model to share patterns across all stores, product families, and forecast horizons.
3. **Leak-Free Validation:** The validation origin is placed three weeks before the end of the training set. Its 16 target days are completely unseen during training, and all training origins end prior to the validation window.
4. **Model Selection & Retraining:** Compares performance against simple baselines, tunes the number of boosting trees on the validation split, retrains using the most recent origins, and generates the final 16-day forecast from `2017-08-15`.

## Key Features & Libraries

- **Language:** Python 3
- **Core libraries:** `pandas`, `numpy`, `matplotlib`, `scikit-learn` (`HistGradientBoostingRegressor`, `permutation_importance`)
- **Hardware:** CPU-only (no GPU required; runs in ~20–30 minutes)

## Usage

1. Download the competition data from [Kaggle](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data):
   - `train.csv`
   - `test.csv`
   - `stores.csv`
   - `oil.csv`
   - `holidays_events.csv`
2. Place the files under `/kaggle/input/store-sales-time-series-forecasting/` (or update the `DATA` path in the first code cell).
3. Run the notebook from top to bottom to reproduce the EDA plots, validation, retraining, and submission file.
```[cite: 2]
