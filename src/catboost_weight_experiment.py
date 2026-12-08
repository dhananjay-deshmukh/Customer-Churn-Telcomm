
import numpy as np
from catboost import CatBoostClassifier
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

weights = [1.0, 1.5, 2.0, 2.769]

for weight in weights:
    fold_scores = {metric: [] for metric in SCORING}

    print(f"\nTesting positive class weight: {weight}")

    for train_idx, val_idx in CV.split(X_train, y_train):
        X_fold_train = X_train.iloc[train_idx]
        X_fold_val = X_train.iloc[val_idx]
        y_fold_train = y_train.iloc[train_idx]
        y_fold_val = y_train.iloc[val_idx]

        model = CatBoostClassifier(
            iterations=400,
            learning_rate=0.02,
            depth=5,
            l2_leaf_reg=9,
            random_strength=0.5,
            scale_pos_weight=weight,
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

    print(f"Weight: {weight}")

    for metric in SCORING:
        values = fold_scores[metric]
        print(
            f"{metric}: "
            f"{np.mean(values):.4f} +/- {np.std(values):.4f}"
        )
