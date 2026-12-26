<div align="center">

# Laptop Price Predictor

**Enter a laptop's specifications and get an estimated market price.**

An end-to-end scikit-learn project: leakage-safe preprocessing, cross-validated tuning,<br>
a held-out test set, and a FastAPI web app on top.

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?logo=fastapi&logoColor=white)
![Test R²](https://img.shields.io/badge/Test_R²-0.80-2ea44f)

[Results](#results) · [Quick start](#quick-start) · [How it works](#how-it-works) · [API](#api) · [Limitations](#limitations)

</div>

![Laptop Price Predictor dashboard](docs/images/dashboard.png)

## Overview

Laptop prices depend on many things at once: brand, processor, memory, storage, graphics card, screen size, and whether the machine is new or refurbished. This project trains a **Random Forest** on 2,160 real listings and serves it through a dashboard where you can change any specification and see the estimate update.

### Highlights

- **One pipeline from raw input to price.** Imputation, scaling, encoding and the model are saved together, so the app sends raw values and never repeats  preprocessing by hand.
- **No data leakage.** The data is split before anything is fitted, and preprocessing is refitted inside every cross-validation fold.
- **Honest evaluation.** The test set is scored once, after tuning is finished.
- **The form builds itself.** Its fields come from the schema saved during training.

## Results

| Metric | Value | Meaning |
|---|---|---|
| Cross-validation RMSE | €366.85 | Average over 5 folds of the training data |
| **Test RMSE** | **€427.61** | Typical error on 432 unseen laptops, with large misses weighted more |
| Test MAE | €257.97 | Average absolute error on the same laptops |
| **Test R²** | **0.80** | Share of price variation the model explains |

For comparison, always guessing the average training price gives a test RMSE of €963.64, so the model cuts that error by more than half.

Expensive laptops are the hard part. The 33 test laptops above €3,000 (8% of the test set) cause 53% of the squared error; without them, the test RMSE is about €305. That is also why MAE is much lower than RMSE.

**Best parameters found:** `n_estimators=100`, `max_depth=None`, `min_samples_split=5`

## Quick start

You need **Python 3.12 or newer**. The saved model was created with scikit-learn 1.10, and older versions cannot load it.

### With uv (recommended)

[uv](https://docs.astral.sh/uv/) installs the exact versions from `uv.lock`.

```bash
git clone https://github.com/Wings-of-Freedom-1/Laptop-Price-Predictor.git
cd Laptop-Price-Predictor
uv run uvicorn api.index:app --reload
```

### With pip

```bash
git clone https://github.com/Wings-of-Freedom-1/Laptop-Price-Predictor.git
cd Laptop-Price-Predictor
pip install "scikit-learn==1.10.0" pandas joblib fastapi "uvicorn[standard]"
uvicorn api.index:app --reload
```

Then open **http://127.0.0.1:8000**.

### Retraining the model

```bash
uv run python train.py
```

This downloads the dataset, runs the grid search, and overwrites `model/laptop_pipeline.joblib` and `model/metrics.json`.

## How it works

```mermaid
flowchart TD
    A["Laptop listings<br/>2,160 rows"] --> B{"80/20 split<br/>random_state = 42"}
    B -->|"1,728 rows"| C["Numeric columns<br/>median imputation + scaling"]
    B -->|"1,728 rows"| D["Categorical columns<br/>most-frequent imputation + one-hot"]
    C --> E["Random Forest"]
    D --> E
    E --> F["GridSearchCV<br/>12 combinations × 5 folds"]
    F --> G["Best pipeline"]
    B -->|"432 rows, used once"| H["Final test score"]
    G --> H
    G --> I["laptop_pipeline.joblib"]
    I --> J["FastAPI + dashboard"]
```

### The data

The dataset is [`laptops.csv`](https://raw.githubusercontent.com/alexeygrigorev/datasets/master/laptops.csv), collected from the Spanish retailer PcComponentes ([collection details](https://github.com/juanmerino89/laptops-data-cleaning)). Prices are in **euros** and range from about €201 to €7,150.

| Type | Features |
|---|---|
| Numeric | RAM, Storage, Screen |
| Categorical | Status, Brand, Model, CPU, Storage type, GPU, Touch |

The full product name is removed because it is unique to each laptop and would not help with new ones.

### Preprocessing

| Column type | Missing values | Transformation |
|---|---|---|
| Numeric | Median | `StandardScaler` |
| Categorical | Most frequent value | `OneHotEncoder(handle_unknown="ignore")` |

`handle_unknown="ignore"` means a brand or processor the model has never seen does not crash the app.

### Tuning

| Parameter | Values tried |
|---|---|
| `n_estimators` | 50, 100 |
| `max_depth` | None, 10, 20 |
| `min_samples_split` | 2, 5 |

That is 12 combinations across 5 folds, or 60 fits, compared by RMSE.

### Why This Prevents Data Leakage

Calculating the median or scaling values using the entire dataset would allow information from the test laptops to influence the training process, resulting in overly optimistic evaluation scores.

By keeping preprocessing steps inside the pipeline, each cross-validation fold calculates its own median and scaling parameters using only its training data. This ensures that validation data remains unseen during preprocessing and produces a more reliable performance evaluation.

### What drives the price

Random Forest importances, added up over each original feature:

| Feature | Importance |
|---|---|
| Storage | 45% |
| CPU | 13% |
| RAM | 13% |
| GPU | 10% |
| Model | 9% |
| Brand | 4% |
| Screen, Touch, Status | 7% combined |

Large storage tends to come with high-end machines, so its share partly reflects the overall class of laptop.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Dashboard |
| `GET` | `/api/health` | Health check |
| `GET` | `/api/metrics` | Scores, best parameters and feature list |
| `GET` | `/api/schema` | Allowed values and ranges for each feature |
| `POST` | `/api/predict` | Price estimate |

```bash
curl -X POST http://127.0.0.1:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"Status": "New", "Brand": "Gigabyte", "Model": "Aorus", "CPU": "Intel Core i7",
       "RAM": 16, "Storage": 1000, "Storage type": "SSD", "GPU": "RTX 3060",
       "Screen": 15.6, "Touch": "No"}'
```

```json
{"predicted_price": 2069.67}
```

A missing numeric field is filled with its training average, and a missing categorical field with its first listed option. Interactive documentation is at `/docs`.

## Project structure

```text
Laptop-Price-Predictor/
├── train.py                      Training, tuning and evaluation
├── api/index.py                  FastAPI backend
├── index.html                    Dashboard
├── model/
│   ├── laptop_pipeline.joblib    Saved preprocessing and model
│   └── metrics.json              Scores, best parameters and form schema
├── pyproject.toml                Dependencies
└── uv.lock                       Exact locked versions
```

## Limitations

- **Currency symbol.** The model predicts euros. The dashboard currently prints a ₹ symbol, but no conversion is applied.
- **Laptops without a graphics card.** 1,371 of the 2,160 rows have no GPU listed. The pipeline fills these with the most common card (RTX 3050), although a blank usually means integrated graphics. A separate "None" category should work better.
- **Model list.** The form shows the first 50 of 113 model names, so some presets fall back to a different model.
- **One retailer, one point in time.** Prices elsewhere, or today, may differ.

## Possible improvements

- Treat a missing GPU as its own category and retrain
- Compare against gradient boosting
- Predict the logarithm of price, to reduce the effect of very expensive laptops
- Replace the fixed ± RMSE range with proper prediction intervals
