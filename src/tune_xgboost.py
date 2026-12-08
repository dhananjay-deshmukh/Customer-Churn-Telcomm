from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV

from data_prep import load_data, build_preprocessor, CV, SCORING

X_train, X_test, y_train, y_test = load_data()

pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=1
    ))
])

param_grid = {
    "model__n_estimators": [200, 300, 400, 500, 700, 900],
    "model__learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08],
    "model__max_depth": [2, 3, 4, 5, 6],
    "model__min_child_weight": [1, 3, 5, 7],
    "model__subsample": [0.7, 0.8, 0.9, 1.0],
    "model__colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "model__reg_lambda": [1, 2, 5, 10],
    "model__reg_alpha": [0, 0.1, 0.5, 1],
}

search = RandomizedSearchCV(
    pipeline,
    param_distributions=param_grid,
    n_iter=40,
    scoring=SCORING,
    refit="accuracy",
    cv=CV,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("Starting XGBoost tuning...")
search.fit(X_train, y_train)

print("\nBEST PARAMETERS:")
print(search.best_params_)

print("\nBEST CV ACCURACY:")
print(round(search.best_score_, 4))

print("\nBEST MODEL - CV RESULTS:")
i = search.best_index_

for metric in SCORING:
    mean = search.cv_results_[f"mean_test_{metric}"][i]
    std = search.cv_results_[f"std_test_{metric}"][i]
    print(f"{metric}: {mean:.4f} +/- {std:.4f}")

