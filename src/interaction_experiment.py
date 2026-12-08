
import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import cross_validate

from data_prep import load_data, CV, SCORING

X_train, X_test, y_train, y_test = load_data()


def add_interactions(X):
    X = X.copy()

    # 1. Contract and tenure interaction
    X["contract_tenure"] = (
        X["Contract"].astype(str) + "_" +
        pd.cut(
            X["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=["Short", "Medium", "Long", "Very_Long"]
        ).astype(str)
    )

    # 2. Internet type and monthly charges
    X["internet_charge"] = (
        X["InternetService"].astype(str) + "_" +
        pd.cut(
            X["MonthlyCharges"],
            bins=[-1, 35, 65, 90, float("inf")],
            labels=["Low", "Medium", "High", "Very_High"]
        ).astype(str)
    )

    # 3. Online security and tech support combination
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
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         categorical_cols)
    ])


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
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X)),
        ("model", model)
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


evaluate(X_train, "ORIGINAL FEATURES")

X_interactions = add_interactions(X_train)
evaluate(X_interactions, "WITH INTERACTION FEATURES")
