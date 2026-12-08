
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

from data_prep import load_data, CV

X_train, X_test, y_train, y_test = load_data()

X_train = X_train.copy()

cat_cols = X_train.select_dtypes(
    include=["str", "object", "category"]
).columns.tolist()

for col in cat_cols:
    X_train[col] = X_train[col].fillna("Missing").astype(str)

oof_probabilities = np.zeros(len(X_train))

print("Generating CatBoost OOF predictions with weight 1.5...")

for fold, (train_idx, val_idx) in enumerate(
    CV.split(X_train, y_train), start=1
):
    X_fold_train = X_train.iloc[train_idx]
    X_fold_val = X_train.iloc[val_idx]
    y_fold_train = y_train.iloc[train_idx]

    model = CatBoostClassifier(
        iterations=400,
        learning_rate=0.02,
        depth=5,
        l2_leaf_reg=9,
        random_strength=0.5,
        scale_pos_weight=1.5,
        loss_function="Logloss",
        cat_features=cat_cols,
        verbose=0,
        random_seed=42,
        thread_count=1,
        allow_writing_files=False
    )

    model.fit(X_fold_train, y_fold_train)

    oof_probabilities[val_idx] = model.predict_proba(
        X_fold_val
    )[:, 1]

    print(f"Completed fold {fold}/5")

print("\nOOF RANKING METRICS")
print(
    "PR-AUC:",
    round(average_precision_score(y_train, oof_probabilities), 4)
)
print(
    "ROC-AUC:",
    round(roc_auc_score(y_train, oof_probabilities), 4)
)

results = []

for threshold in np.arange(0.35, 0.61, 0.01):
    predictions = (oof_probabilities >= threshold).astype(int)

    results.append({
        "threshold": round(float(threshold), 2),
        "accuracy": accuracy_score(y_train, predictions),
        "precision": precision_score(
            y_train, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_train, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_train, predictions, zero_division=0
        )
    })

results.sort(key=lambda x: x["f1"], reverse=True)

print("\nTOP 10 THRESHOLDS BY F1")

for row in results[:10]:
    print(row)

print("\nDEFAULT THRESHOLD 0.50")

for row in results:
    if row["threshold"] == 0.50:
        print(row)
        break

print("\nBEST THRESHOLD BY ACCURACY")
print(max(results, key=lambda x: x["accuracy"]))
