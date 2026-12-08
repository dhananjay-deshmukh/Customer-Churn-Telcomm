import json
import joblib
import sklearn
import xgboost

from pathlib import Path
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from data_prep import load_data, build_preprocessor

# Load the shared training split. Do not use the test split.
X_train, _, y_train, _ = load_data()

best_params = {
    "n_estimators": 700,
    "learning_rate": 0.01,
    "max_depth": 4,
    "min_child_weight": 5,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 1,
    "reg_alpha": 1,
}

pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", XGBClassifier(
        **best_params,
        random_state=42,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=1,
    )),
])

print("Training XGBoost on the training split...")
pipeline.fit(X_train, y_train)

Path("models").mkdir(exist_ok=True)
joblib.dump(pipeline, "models/xgboost.joblib")

metadata = {
    "best_params": best_params,
    "selection_criterion": "mean CV accuracy",
    "cv_metrics": {
        "pr_auc_mean": 0.6707,
        "pr_auc_std": 0.0208,
        "roc_auc": 0.8491,
        "accuracy": 0.8064,
        "precision": 0.6699,
        "recall": 0.5338,
        "f1": 0.5938,
    },
    "training_rows": len(X_train),
    "random_state": 42,
    "sklearn_version": sklearn.__version__,
    "xgboost_version": xgboost.__version__,
}

with open("models/xgboost.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\nSaved:")
print("models/xgboost.joblib")
print("models/xgboost.json")
print("Training rows:", len(X_train))
