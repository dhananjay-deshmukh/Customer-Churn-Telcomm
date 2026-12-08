import json
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from data_prep import load_data, build_preprocessor

# Load the same training split
X_train, X_test, y_train, y_test = load_data()

# Best Random Forest configuration (V2)
rf_pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", RandomForestClassifier(
        n_estimators=900,
        max_depth=8,
        min_samples_split=25,
        min_samples_leaf=6,
        max_features=0.6,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# Train on the complete training set
rf_pipeline.fit(X_train, y_train)

# Save trained pipeline
Path("models").mkdir(exist_ok=True)
joblib.dump(rf_pipeline, "models/random_forest.joblib")

# Save 5-fold CV metrics (V2 results)
metrics = {
    "model": "Random Forest",
    "primary_metric": "average_precision",
    "cv_folds": 5,
    "random_state": 42,
    "parameters": {
        "n_estimators": 900,
        "max_depth": 8,
        "min_samples_split": 25,
        "min_samples_leaf": 6,
        "max_features": 0.6,
        "class_weight": "balanced"
    },
    "cv_metrics": {
        "average_precision": {"mean": 0.6652, "std": 0.0209},
        "roc_auc": {"mean": 0.8466, "std": 0.0100},
        "accuracy": {"mean": 0.7595, "std": 0.0124},
        "precision": {"mean": 0.5321, "std": 0.0162},
        "recall": {"mean": 0.7746, "std": 0.0322},
        "f1": {"mean": 0.6308, "std": 0.0208}
    }
}

with open("models/random_forest.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("Random Forest pipeline saved successfully!")
print("Model: models/random_forest.joblib")
print("Metrics: models/random_forest.json")
