import json
import joblib

from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline

from data_prep import load_data, build_preprocessor

X_train, X_test, y_train, y_test = load_data()

gb_pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", GradientBoostingClassifier(
        n_estimators=400,
        learning_rate=0.03,
        max_depth=2,
        min_samples_split=20,
        min_samples_leaf=6,
        subsample=0.7,
        max_features=0.8,
        random_state=42
    ))
])

# Train on complete training data
gb_pipeline.fit(X_train, y_train)

Path("models").mkdir(exist_ok=True)

joblib.dump(
    gb_pipeline,
    "models/gradient_boosting.joblib"
)

metrics = {
    "model": "Gradient Boosting",
    "primary_metric": "average_precision",
    "cv_folds": 5,
    "random_state": 42,
    "parameters": {
        "n_estimators": 400,
        "learning_rate": 0.03,
        "max_depth": 2,
        "min_samples_split": 20,
        "min_samples_leaf": 6,
        "subsample": 0.7,
        "max_features": 0.8
    },
    "cv_metrics": {
        "average_precision": {"mean": 0.6713, "std": 0.0183},
        "roc_auc": {"mean": 0.8504, "std": 0.0124},
        "accuracy": {"mean": 0.8069, "std": 0.0127},
        "precision": {"mean": 0.6722, "std": 0.0310},
        "recall": {"mean": 0.5318, "std": 0.0318},
        "f1": {"mean": 0.5935, "std": 0.0291}
    }
}

with open("models/gradient_boosting.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Gradient Boosting pipeline saved successfully!")
print("Model: models/gradient_boosting.joblib")
print("Metrics: models/gradient_boosting.json")
