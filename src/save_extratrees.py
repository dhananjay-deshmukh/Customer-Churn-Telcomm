
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from data_prep import load_data, build_preprocessor, CV


X_train, X_test, y_train, y_test = load_data()

best_params = {
    "n_estimators": 700,
    "min_samples_split": 15,
    "min_samples_leaf": 3,
    "max_features": 0.5,
    "max_depth": 8,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": 1
}

model = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("classifier", ExtraTreesClassifier(**best_params))
])

scoring = {
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}

print("Evaluating tuned ExtraTrees...")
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

print("\nTUNED EXTRATREES RESULTS")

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


print("\nTraining final ExtraTrees model...")
model.fit(X_train, y_train)

Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/extratrees.joblib")

output = {
    "model": "ExtraTrees",
    "best_params": best_params,
    "cv_metrics": metrics
}

with open("models/extratrees.json", "w") as f:
    json.dump(output, f, indent=4)

print("\nSaved:")
print("models/extratrees.joblib")
print("models/extratrees.json")
