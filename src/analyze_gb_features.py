
import pandas as pd

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline

from data_prep import load_data, build_preprocessor

X_train, X_test, y_train, y_test = load_data()

pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("model", GradientBoostingClassifier(
        n_estimators=400,
        learning_rate=0.03,
        max_depth=2,
        min_samples_split=20,
        min_samples_leaf=6,
        subsample=0.7,
        max_features=0.8,
        random_state=42
    ))
])

print("Training Gradient Boosting on training data...")
pipeline.fit(X_train, y_train)

preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]

feature_names = preprocessor.get_feature_names_out()
importances = model.feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values("importance", ascending=False)

print("\nTOP 20 IMPORTANT FEATURES:")
print(importance_df.head(20).to_string(index=False))

importance_df.to_csv("results/gb_feature_importance.csv", index=False)

print("\nSaved to results/gb_feature_importance.csv")
