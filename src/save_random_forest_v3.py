
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from data_prep import load_data, build_preprocessor, CV


X_train, X_test, y_train, y_test = load_data()

best_params = {
    "n_estimators": 700,
    "min_samples_split": 25,
    "min_samples_leaf": 3,
    "max_samples": 0.6,
    "max_features": 0.8,
    "max_depth": 6,
    "class_weight": None,
    "random_state": 42,
    "n_jobs": 1
}

model = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("classifier", RandomForestClassifier(**best_params))
])

scoring = {
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}

print("Evaluating tuned Random Forest V3...")
print("CV folds:", CV.get_n_splits())

results = cross_validate(
    model,
    X_train,
    y_train,
    cv=CV,
    scoring=scoring,
    n_jobs=1,
    return_train_score=False
)

metrics = {}

print("\nRANDOM FOREST V3 RESULTS")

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


print("\nTraining final Random Forest V3...")

model.fit(X_train, y_train)

Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/random_forest_v3.joblib")

output = {
    "model": "Random Forest V3",
    "best_params": best_params,
    "cv_metrics": metrics
}

with open("models/random_forest_v3.json", "w") as f:
    json.dump(output, f, indent=4)

print("\nSaved:")
print("models/random_forest_v3.joblib")
print("models/random_forest_v3.json")
