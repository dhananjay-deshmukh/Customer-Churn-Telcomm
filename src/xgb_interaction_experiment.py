
import pandas as pd
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import cross_validate

from data_prep import load_data, CV, SCORING

X_train, X_test, y_train, y_test = load_data()


def add_interactions(X):
    X = X.copy()

    X["contract_tenure"] = (
        X["Contract"].astype(str) + "_" +
        pd.cut(
            X["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=["Short", "Medium", "Long", "Very_Long"]
        ).astype(str)
    )

    X["internet_charge"] = (
        X["InternetService"].astype(str) + "_" +
        pd.cut(
            X["MonthlyCharges"],
            bins=[-1, 35, 65, 90, float("inf")],
            labels=["Low", "Medium", "High", "Very_High"]
        ).astype(str)
    )

    X["security_support"] = (
        X["OnlineSecurity"].astype(str) + "_" +
        X["TechSupport"].astype(str)
    )

    return X


def build_preprocessor(X):
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

    return ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), categorical_cols)
    ])


def evaluate(X, label):
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X)),
        ("model", XGBClassifier(
            n_estimators=700,
            learning_rate=0.01,
            max_depth=4,
            min_child_weight=5,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1,
            reg_alpha=1,
            random_state=42,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=1
        ))
    ])

    scores = cross_validate(
        pipeline, X, y_train,
        cv=CV, scoring=SCORING, n_jobs=-1
    )

    print(f"\n{label}")

    for metric in SCORING:
        values = scores[f"test_{metric}"]
        print(
            f"{metric}: "
            f"{values.mean():.4f} +/- {values.std():.4f}"
        )


evaluate(X_train, "ORIGINAL FEATURES")

X_interactions = add_interactions(X_train)
evaluate(X_interactions, "WITH INTERACTION FEATURES")
