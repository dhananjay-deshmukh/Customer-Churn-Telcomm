from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV

from data_prep import (
    load_data,
    build_preprocessor,
    CV,
    SCORING,
)

X_train, X_test, y_train, y_test = load_data()

pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", GradientBoostingClassifier(
        random_state=42
    ))
])

param_grid = {
    "model__n_estimators": [100, 150, 200, 300, 400],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1],
    "model__max_depth": [2, 3, 4, 5],
    "model__min_samples_split": [2, 5, 10, 20],
    "model__min_samples_leaf": [1, 2, 4, 6],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__max_features": [None, "sqrt", 0.5, 0.8]
}

search = RandomizedSearchCV(
    pipeline,
    param_distributions=param_grid,
    n_iter=40,
    scoring=SCORING,
    refit="average_precision",
    cv=CV,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("Starting Gradient Boosting tuning...")

search.fit(X_train, y_train)

print("\nBEST PARAMETERS:")
print(search.best_params_)

print("\nBEST CV PR-AUC:")
print(round(search.best_score_, 4))

print("\nBEST MODEL - CV RESULTS:")

i = search.best_index_

for metric in SCORING:
    mean = search.cv_results_[f"mean_test_{metric}"][i]
    std = search.cv_results_[f"std_test_{metric}"][i]
    print(f"{metric}: {mean:.4f} +/- {std:.4f}")
