from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate

from data_prep import (
    load_data,
    build_preprocessor,
    CV,
    SCORING,
)

# Load training data
X_train, X_test, y_train, y_test = load_data()

# Build pipeline
rf_pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# 5-fold cross-validation on training data only
results = cross_validate(
    rf_pipeline,
    X_train,
    y_train,
    cv=CV,
    scoring=SCORING,
    n_jobs=-1
)

# Display results
print("\nRANDOM FOREST - 5 FOLD CV RESULTS")

for metric in SCORING:
    scores = results[f"test_{metric}"]
    print(
        f"{metric}: {scores.mean():.4f} "
        f"+/- {scores.std():.4f}"
    )
