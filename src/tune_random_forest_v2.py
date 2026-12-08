
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV

from data_prep import load_data, build_preprocessor, CV, SCORING

X_train, X_test, y_train, y_test = load_data()

pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", RandomForestClassifier(
        random_state=42,
        n_jobs=1
    ))
])

param_grid = {
    "model__n_estimators": [500, 700, 900, 1100],
    "model__max_depth": [8, 10, 12, 14, 16],
    "model__min_samples_split": [10, 15, 20, 25, 30],
    "model__min_samples_leaf": [2, 3, 4, 5, 6],
    "model__max_features": ["sqrt", 0.4, 0.5, 0.6, 0.8],
    "model__class_weight": [None, "balanced", "balanced_subsample"]
}

search = RandomizedSearchCV(
    pipeline,
    param_distributions=param_grid,
    n_iter=60,
    scoring=SCORING,
    refit="average_precision",
    cv=CV,
    random_state=123,
    n_jobs=-1,
    verbose=1
)

print("Starting refined Random Forest tuning...")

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
