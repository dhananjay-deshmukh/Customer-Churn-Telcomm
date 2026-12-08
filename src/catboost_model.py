
import numpy as np
from catboost import CatBoostClassifier
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from data_prep import load_data, CV, SCORING

X_train, X_test, y_train, y_test = load_data()

X_train = X_train.copy()

cat_cols = X_train.select_dtypes(
    include=["str", "object", "category"]
).columns.tolist()

for col in cat_cols:
    X_train[col] = X_train[col].fillna("Missing").astype(str)

scores = {metric: [] for metric in SCORING}

for fold, (train_idx, val_idx) in enumerate(
    CV.split(X_train, y_train), start=1
):
    X_fold_train = X_train.iloc[train_idx]
    X_fold_val = X_train.iloc[val_idx]

    y_fold_train = y_train.iloc[train_idx]
    y_fold_val = y_train.iloc[val_idx]

    model = CatBoostClassifier(
        iterations=700,
        learning_rate=0.03,
        depth=5,
        l2_leaf_reg=5,
        loss_function="Logloss",
        cat_features=cat_cols,
        verbose=0,
        random_seed=42,
        thread_count=1,
        allow_writing_files=False
    )

    model.fit(X_fold_train, y_fold_train)

    predictions = model.predict(X_fold_val).ravel()
    probabilities = model.predict_proba(X_fold_val)[:, 1]

    scores["average_precision"].append(
        average_precision_score(y_fold_val, probabilities)
    )
    scores["roc_auc"].append(
        roc_auc_score(y_fold_val, probabilities)
    )
    scores["accuracy"].append(
        accuracy_score(y_fold_val, predictions)
    )
    scores["precision"].append(
        precision_score(y_fold_val, predictions, zero_division=0)
    )
    scores["recall"].append(
        recall_score(y_fold_val, predictions, zero_division=0)
    )
    scores["f1"].append(
        f1_score(y_fold_val, predictions, zero_division=0)
    )

print("\nCATBOOST - 5 FOLD CV RESULTS")

for metric in SCORING:
    values = scores[metric]
    print(f"{metric}: {np.mean(values):.4f} +/- {np.std(values):.4f}")

