from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate

from data_prep import (
    load_data,
    build_preprocessor,
    CV,
    SCORING,
)

X_train, X_test, y_train, y_test = load_data()

xgb_pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", XGBClassifier(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=3,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2,
        random_state=42,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=1
    ))
])

results = cross_validate(
    xgb_pipeline,
    X_train,
    y_train,
    cv=CV,
    scoring=SCORING,
    n_jobs=-1
)

print("\nXGBOOST - 5 FOLD CV RESULTS")

for metric in SCORING:
    scores = results[f"test_{metric}"]
    print(f"{metric}: {scores.mean():.4f} +/- {scores.std():.4f}")
