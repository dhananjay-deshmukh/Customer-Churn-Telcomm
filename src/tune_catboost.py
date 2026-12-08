
import numpy as np
from sklearn.model_selection import ParameterSampler
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from catboost import CatBoostClassifier

from data_prep import load_data, CV, SCORING

X_train, X_test, y_train, y_test = load_data()

X_train = X_train.copy()

cat_cols = X_train.select_dtypes(
    include=["str", "object", "category"]
).columns.tolist()

for col in cat_cols:
    X_train[col] = X_train[col].fillna("Missing").astype(str)

param_dist = {
    "iterations": [400, 600, 800, 1000],
    "learning_rate": [0.01, 0.02, 0.03, 0.05],
    "depth": [4, 5, 6, 7, 8],
    "l2_leaf_reg": [3, 5, 7, 9],
    "random_strength": [0.5, 1, 2],
}

configs = list(ParameterSampler(
    param_dist,
    n_iter=30,
    random_state=42
))

best_accuracy = -1
best_params = None

print("Starting CatBoost tuning: 30 configurations x 5 folds")

for i, params in enumerate(configs, start=1):
    fold_scores = {metric: [] for metric in SCORING}

    for train_idx, val_idx in CV.split(X_train, y_train):
        X_fold_train = X_train.iloc[train_idx]
        X_fold_val = X_train.iloc[val_idx]
        y_fold_train = y_train.iloc[train_idx]
        y_fold_val = y_train.iloc[val_idx]

        model = CatBoostClassifier(
            **params,
            loss_function="Logloss",
            cat_features=cat_cols,
            verbose=0,
            random_seed=42,
            thread_count=1,
            allow_writing_files=False
        )

        model.fit(X_fold_train, y_fold_train)

        pred = model.predict(X_fold_val).ravel()
        prob = model.predict_proba(X_fold_val)[:, 1]

        fold_scores["average_precision"].append(
            average_precision_score(y_fold_val, prob)
        )
        fold_scores["roc_auc"].append(
            roc_auc_score(y_fold_val, prob)
        )
        fold_scores["accuracy"].append(
            accuracy_score(y_fold_val, pred)
        )
        fold_scores["precision"].append(
            precision_score(y_fold_val, pred, zero_division=0)
        )
        fold_scores["recall"].append(
            recall_score(y_fold_val, pred, zero_division=0)
        )
        fold_scores["f1"].append(
            f1_score(y_fold_val, pred, zero_division=0)
        )

    mean_accuracy = np.mean(fold_scores["accuracy"])

    print(
        f"Config {i}/30 | "
        f"Accuracy: {mean_accuracy:.4f} | "
        f"PR-AUC: {np.mean(fold_scores['average_precision']):.4f}"
    )

    if mean_accuracy > best_accuracy:
        best_accuracy = mean_accuracy
        best_params = params.copy()
        best_scores = {
            metric: values.copy()
            for metric, values in fold_scores.items()
        }

print("\nBEST CATBOOST PARAMETERS")
print(best_params)

print("\nTUNED CATBOOST - 5 FOLD CV RESULTS")

for metric in SCORING:
    values = best_scores[metric]
    print(f"{metric}: {np.mean(values):.4f} +/- {np.std(values):.4f}")

print(f"\nBest CV accuracy: {best_accuracy:.4f}")
