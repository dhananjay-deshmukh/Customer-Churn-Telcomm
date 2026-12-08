import pandas as pd

from src.data_prep import NUMERIC_COLS, CATEGORICAL_COLS


class TelcoInferencePipeline:
    """
    Wraps a fitted native-categorical model with its input preparation.
    Accepts the 19 cleaned Telco feature columns.
    """

    def __init__(self, estimator, mode):
        if mode not in ("lightgbm", "catboost"):
            raise ValueError("mode must be 'lightgbm' or 'catboost'")

        self.estimator = estimator
        self.mode = mode

    def prepare(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        X = X.copy()

        # Allow an original customer ID column, but never use it for prediction.
        X = X.drop(columns=["customerID", "Churn"], errors="ignore")

        expected = NUMERIC_COLS + CATEGORICAL_COLS
        missing = [col for col in expected if col not in X.columns]

        if missing:
            raise ValueError(f"Missing required input columns: {missing}")

        X["TotalCharges"] = pd.to_numeric(
            X["TotalCharges"], errors="coerce"
        ).fillna(0.0)

        X["SeniorCitizen"] = X["SeniorCitizen"].replace({
            0: "No", 1: "Yes", "0": "No", "1": "Yes"
        })

        for col in CATEGORICAL_COLS:
            X[col] = X[col].fillna("Missing")

            if self.mode == "lightgbm":
                X[col] = X[col].astype("category")
            else:
                X[col] = X[col].astype(str)

        return X

    @property
    def classes_(self):
        return self.estimator.classes_

    def predict(self, X):
        return self.estimator.predict(self.prepare(X))

    def predict_proba(self, X):
        return self.estimator.predict_proba(self.prepare(X))
