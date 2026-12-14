import json
from datetime import datetime
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("../data/delivery.csv")

# 2. Feature Engineering: Peak Hour flag (Lunch: 12-2 PM, Dinner: 7-10 PM)
df["Is_Peak_Hour"] = df["Order_Hour"].apply(
    lambda h: 1 if (12 <= h <= 14) or (19 <= h <= 22) else 0
)

# 3. Drop ID, raw date, and leaky post-trip columns
drop_cols = ["Order_ID", "Order_Date", "Average_Speed_kmph", "Time_taken_min"]
X = df.drop(columns=drop_cols)
y = df["Time_taken_min"]

# 4. Train-Test Split BEFORE preprocessing (prevents data leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Preprocessing Pipeline (Scale numbers + One-Hot Encode categories)
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "str"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ]
)

# 6. Baseline Model: Linear Regression
lr_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])
lr_pipeline.fit(X_train, y_train)
lr_preds = lr_pipeline.predict(X_test)

lr_metrics = {
    "mae": round(float(mean_absolute_error(y_test, lr_preds)), 3),
    "rmse": round(float(root_mean_squared_error(y_test, lr_preds)), 3),
    "r2": round(float(r2_score(y_test, lr_preds)), 4),
}

# 7. Production Model: HistGradientBoostingRegressor
gb_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.08,
        max_depth=6,
        random_state=42
    ))
])
gb_pipeline.fit(X_train, y_train)
gb_preds = gb_pipeline.predict(X_test)

gb_metrics = {
    "mae": round(float(mean_absolute_error(y_test, gb_preds)), 3),
    "rmse": round(float(root_mean_squared_error(y_test, gb_preds)), 3),
    "r2": round(float(r2_score(y_test, gb_preds)), 4),
}

# 8. Export trained pipeline & permanent JSON experiment record
artifact_path = "../artifacts/eta_pipeline.pkl"
metrics_path = "../artifacts/model_metrics.json"

joblib.dump(gb_pipeline, artifact_path)

report = {
    "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "dataset_rows": int(len(df)),
    "train_samples": int(len(X_train)),
    "test_samples": int(len(X_test)),
    "dropped_leaky_columns": ["Order_ID", "Order_Date", "Average_Speed_kmph"],
    "engineered_features": ["Is_Peak_Hour"],
    "numerical_features": num_cols,
    "categorical_features": cat_cols,
    "baseline_linear_regression": lr_metrics,
    "production_gradient_boosting": gb_metrics,
}

with open(metrics_path, "w") as f:
    json.dump(report, f, indent=4)

print("Linear Regression:", lr_metrics)
print("Gradient Boosting:", gb_metrics)
print(f"\nSaved model to {artifact_path}")
print(f"Saved permanent record to {metrics_path}")
