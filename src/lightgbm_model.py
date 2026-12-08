
import json
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    make_scorer,
    average_precision_score,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from data_prep import load_data, CV


# Load common training data
X_train, X_test, y_train, y_test = load_data()

X_train = X_train.copy()

# Identify categorical and numerical columns
cat_cols = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

num_cols = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

# Convert categorical columns to pandas category dtype
for col in cat_cols:
    X_train[col] = X_train[col].fillna("Missing").astype("category")


# LightGBM model
model = LGBMClassifier(
    objective="binary",
    n_estimators=500,
    learning_rate=0.03,
    num_leaves=15,
    max_depth=-1,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=2,
    reg_alpha=0.1,
    is_unbalance=False,
    random_state=42,
    n_jobs=1,
    verbosity=-1
)


# Scoring
scoring = {
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}


print("Training LightGBM baseline...")
print("Training shape:", X_train.shape)
print("Categorical columns:", cat_cols)
print("Numerical columns:", num_cols)
print("CV folds:", CV.get_n_splits())


# Five-fold cross-validation
results = cross_validate(
    model,
    X_train,
    y_train,
    cv=CV,
    scoring=scoring,
    n_jobs=1,
    return_train_score=False
)


print("\nLIGHTGBM BASELINE RESULTS")

metrics = {}

for metric in scoring:
    values = results["test_" + metric]

    metrics[metric] = {
        "mean": float(np.mean(values)),
        "std": float(np.std(values))
    }

    print(
        f"{metric}: "
        f"{np.mean(values):.4f} "
        f"+/- {np.std(values):.4f}"
    )


# Save CV results
Path("models").mkdir(exist_ok=True)

with open("models/lightgbm_baseline.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nSaved results to models/lightgbm_baseline.json")
