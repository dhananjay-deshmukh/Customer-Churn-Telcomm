
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from data_prep import (
    load_data,
    build_preprocessor,
    CV
)


# Load common training data
X_train, X_test, y_train, y_test = load_data()

# Preprocessing + ExtraTrees pipeline
model = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("classifier", ExtraTreesClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=10,
        min_samples_leaf=3,
        max_features="sqrt",
        class_weight=None,
        random_state=42,
        n_jobs=1
    ))
])


scoring = {
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}


print("Training ExtraTrees baseline...")
print("Training shape:", X_train.shape)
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

print("\nEXTRATREES BASELINE RESULTS")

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


# Save results
Path("models").mkdir(exist_ok=True)

with open("models/extratrees_baseline.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nSaved to models/extratrees_baseline.json")
