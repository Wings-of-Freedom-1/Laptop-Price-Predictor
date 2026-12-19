# train.py
import os, json, joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = "https://raw.githubusercontent.com/alexeygrigorev/datasets/master/laptops.csv"
df = pd.read_csv(URL)

# Drop the unique product name — it won't generalize to new laptops
for col in ["Laptop"]:
    if col in df.columns:
        df = df.drop(columns=[col])

TARGET = "Final Price"
X = df.drop(columns=[TARGET])
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

numeric_cols = X_train.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = [c for c in X_train.columns if c not in numeric_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ],
    remainder="drop",
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(random_state=42)),
])

param_grid = {
    "model__n_estimators": [50, 100],
    "model__max_depth": [None, 10, 20],
    "model__min_samples_split": [2, 5],
}
grid_search = GridSearchCV(
    pipeline, param_grid, cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1, verbose=1,
)
grid_search.fit(X_train, y_train)

best_pipeline = grid_search.best_estimator_
cv_rmse = -grid_search.best_score_

y_pred = best_pipeline.predict(X_test)
test_rmse = root_mean_squared_error(y_test, y_pred)
test_r2 = best_pipeline.score(X_test, y_test)

os.makedirs("model", exist_ok=True)
joblib.dump(best_pipeline, "model/laptop_pipeline.joblib")

# Build schema for UI + API type coercion
schema = {}
for col in X.columns:
    if col in numeric_cols:
        schema[col] = {
            "type": "numeric",
            "min": float(X_train[col].min()),
            "max": float(X_train[col].max()),
            "mean": float(X_train[col].mean()),
        }
    else:
        uniques = sorted(X_train[col].dropna().astype(str).unique().tolist())
        schema[col] = {
            "type": "categorical",
            "options": uniques[:50],
            "n_unique": len(uniques),
        }

metrics = {
    "best_params": grid_search.best_params_,
    "cv_rmse": round(float(cv_rmse), 2),
    "test_rmse": round(float(test_rmse), 2),
    "test_r2": round(float(test_r2), 4),
    "n_features": len(X.columns),
    "features": list(X.columns),
    "numeric_cols": numeric_cols,
    "cat_cols": cat_cols,
    "schema": schema,
    "random_state": 42,
    "n_folds": 5,
}
with open("model/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("✅ Training complete")
print(json.dumps({k: v for k, v in metrics.items() if k != "schema"}, indent=2))