
import pandas as pd

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_validate

from data_prep import load_data, CV, SCORING
from feature_engineering import add_features


def build_preprocessor(X):
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    return ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         categorical_cols)
    ])


X_train, X_test, y_train, y_test = load_data()

# Original features
X_original = X_train.copy()

# Engineered features
X_engineered = add_features(X_train)

model = GradientBoostingClassifier(
    n_estimators=400,
    learning_rate=0.03,
    max_depth=2,
    min_samples_split=20,
    min_samples_leaf=6,
    subsample=0.7,
    max_features=0.8,
    random_state=42
)

def evaluate(X, label):
    pipeline = __import__("sklearn.pipeline", fromlist=["Pipeline"]).Pipeline([
        ("preprocessor", build_preprocessor(X)),
        ("model", clone(model))
    ])

    scores = cross_validate(
        pipeline,
        X,
        y_train,
        cv=CV,
        scoring=SCORING,
        n_jobs=-1
    )

    print(f"\n{label}")
    for metric in SCORING:
        values = scores[f"test_{metric}"]
        print(f"{metric}: {values.mean():.4f} +/- {values.std():.4f}")


evaluate(X_original, "ORIGINAL FEATURES")
evaluate(X_engineered, "ENGINEERED FEATURES")
