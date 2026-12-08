
import json
from pathlib import Path

from catboost import CatBoostClassifier

from data_prep import load_data

X_train, X_test, y_train, y_test = load_data()

X_train = X_train.copy()

cat_cols = X_train.select_dtypes(
    include=["str", "object", "category"]
).columns.tolist()

for col in cat_cols:
    X_train[col] = X_train[col].fillna("Missing").astype(str)

model = CatBoostClassifier(
    iterations=400,
    learning_rate=0.02,
    depth=5,
    l2_leaf_reg=9,
    random_strength=0.5,
    loss_function="Logloss",
    cat_features=cat_cols,
    verbose=0,
    random_seed=42,
    thread_count=1,
    allow_writing_files=False
)

model.fit(X_train, y_train)

Path("models").mkdir(exist_ok=True)

model.save_model("models/catboost.cbm")

metrics = {
    "model": "CatBoost Tuned",
    "best_params": {
        "iterations": 400,
        "learning_rate": 0.02,
        "depth": 5,
        "l2_leaf_reg": 9,
        "random_strength": 0.5
    },
    "cv_metrics": {
        "average_precision": {"mean": 0.6698, "std": 0.0228},
        "roc_auc": {"mean": 0.8495, "std": 0.0112},
        "accuracy": {"mean": 0.8076, "std": 0.0132},
        "precision": {"mean": 0.6738, "std": 0.0344},
        "recall": {"mean": 0.5344, "std": 0.0252},
        "f1": {"mean": 0.5958, "std": 0.0266}
    }
}

with open("models/catboost.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("CatBoost model and metrics saved successfully.")
