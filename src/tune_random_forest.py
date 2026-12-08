from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV

from data_prep import (
    load_data,
    build_preprocessor,
    CV,
    SCORING,
    PRIMARY_METRIC,
)

X_train, X_test, y_train, y_test = load_data()

pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", RandomForestClassifier(
        random_state=42,
        n_jobs=1
    ))
])

param_grid = {
    "model__n_estimators": [200, 300, 500, 700],
    "model__max_depth": [None, 10, 15, 20, 30],
    "model__min_samples_split": [2, 5, 10, 20],
    "model__min_samples_leaf": [1, 2, 4, 8],
    "model__max_features": ["sqrt", 0.5, 0.8],
    "model__class_weight": [
        None,
        "balanced",
        "balanced_subsample"
    ]
}

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=40,
    scoring=SCORING,
    refit=PRIMARY_METRIC,
    cv=CV,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("Starting Random Forest hyperparameter tuning...")

search.fit(X_train, y_train)

print("\nBEST PARAMETERS:")
print(search.best_params_)

print("\nBEST CV PR-AUC:")
print(round(search.best_score_, 4))

print("\nBEST MODEL - CV RESULTS:")

best_index = search.best_index_

for metric in SCORING:
    mean = search.cv_results_[f"mean_test_{metric}"][best_index]
    std = search.cv_results_[f"std_test_{metric}"][best_index]

    print(f"{metric}: {mean:.4f} +/- {std:.4f}")

