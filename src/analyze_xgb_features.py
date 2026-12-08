import pandas as pd
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline

from data_prep import load_data, build_preprocessor

X_train, X_test, y_train, y_test = load_data()

pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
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

pipeline.fit(X_train, y_train)

preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]

feature_names = preprocessor.get_feature_names_out()
importances = model.feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values("importance", ascending=False)

print("\nTOP 20 XGBOOST FEATURES")
print(importance_df.head(20).to_string(index=False))

importance_df.to_csv("results/xgb_feature_importance.csv", index=False)
