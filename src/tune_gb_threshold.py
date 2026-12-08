
import numpy as np
import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
)

from data_prep import load_data, build_preprocessor, CV

X_train, X_test, y_train, y_test = load_data()

pipeline = Pipeline([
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

print("Generating Gradient Boosting OOF predictions...")

probabilities = cross_val_predict(
    pipeline,
    X_train,
    y_train,
    cv=CV,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

print("OOF predictions generated.")

thresholds = np.arange(0.20, 0.81, 0.01)
results = []

for threshold in thresholds:
    predictions = (probabilities >= threshold).astype(int)

    results.append({
        "threshold": round(threshold, 2),
        "accuracy": accuracy_score(y_train, predictions),
        "precision": precision_score(y_train, predictions, zero_division=0),
        "recall": recall_score(y_train, predictions, zero_division=0),
        "f1": f1_score(y_train, predictions, zero_division=0),
    })

df = pd.DataFrame(results)

print("\nTOP 10 THRESHOLDS BY ACCURACY:")
print(
    df.sort_values("accuracy", ascending=False)
      .head(10)
      .to_string(index=False)
)

print("\nTOP 10 THRESHOLDS BY F1:")
print(
    df.sort_values("f1", ascending=False)
      .head(10)
      .to_string(index=False)
)

print("\nTHRESHOLD-INDEPENDENT METRICS:")
print("PR-AUC:", round(average_precision_score(y_train, probabilities), 4))
print("ROC-AUC:", round(roc_auc_score(y_train, probabilities), 4))
