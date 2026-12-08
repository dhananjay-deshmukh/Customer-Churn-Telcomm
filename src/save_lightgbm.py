
import json
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import cross_validate

from data_prep import load_data, CV


X_train, X_test, y_train, y_test = load_data()

X_train = X_train.copy()

cat_cols = X_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

for col in cat_cols:
    X_train[col] = X_train[col].fillna("Missing").astype("category")

best_params = {
    "subsample": 1.0,
    "reg_lambda": 9,
    "reg_alpha": 0.5,
    "num_leaves": 10,
    "n_estimators": 300,
    "min_child_samples": 40,
    "max_depth": 4,
    "learning_rate": 0.02,
    "colsample_bytree": 0.7
}

model = LGBMClassifier(
    objective="binary",
    random_state=42,
    n_jobs=1,
    verbosity=-1,
    **best_params
)

scoring = {
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}

print("Evaluating tuned LightGBM...")
print("CV folds:", CV.get_n_splits())

results = cross_validate(
    model,
    X_train,
    y_train,
    cv=CV,
    scoring=scoring,
    n_jobs=1,
    return_train_score=False,
)

metrics = {}

print("\nTUNED LIGHTGBM RESULTS")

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


# Train final model on the complete training split
print("\nTraining final LightGBM model...")

model.fit(
    X_train,
    y_train,
    categorical_feature=cat_cols
)

Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/lightgbm.joblib")

output = {
    "model": "LightGBM",
    "best_params": best_params,
    "cv_metrics": metrics
}

with open("models/lightgbm.json", "w") as f:
    json.dump(output, f, indent=4)

print("\nSaved:")
print("models/lightgbm.joblib")
print("models/lightgbm.json")
