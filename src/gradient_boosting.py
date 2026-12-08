from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate

from data_prep import (
    load_data,
    build_preprocessor,
    CV,
    SCORING,
)

X_train, X_test, y_train, y_test = load_data()

gb_pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=42
    ))
])

results = cross_validate(
    gb_pipeline,
    X_train,
    y_train,
    cv=CV,
    scoring=SCORING,
    n_jobs=-1
)

print("\nGRADIENT BOOSTING - 5 FOLD CV RESULTS")

for metric in SCORING:
    scores = results[f"test_{metric}"]
    print(f"{metric}: {scores.mean():.4f} +/- {scores.std():.4f}")
