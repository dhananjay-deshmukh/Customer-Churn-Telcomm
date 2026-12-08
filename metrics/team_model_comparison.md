
# Team Model Comparison - Customer Churn Prediction

## Evaluation Setup

- Dataset: IBM Telco Customer Churn
- Training samples: 5,634
- Test samples: 1,409
- Train-test split: 80:20
- Random state: 42
- Cross-validation: Stratified 5-Fold
- Primary metric: PR-AUC (Average Precision)
- Test set must remain untouched during model selection.

## 1. Model Performance

| Model | PR-AUC (Mean ± Std) | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.6652 ± 0.0209 | 0.8466 | 0.7595 | 0.5321 | 0.7746 | 0.6308 |
| Gradient Boosting | 0.6713 ± 0.0183 | 0.8504 | 0.8069 | 0.6722 | 0.5318 | 0.5935 |
| XGBoost | 0.6707 ± 0.0208 | 0.8491 | 0.8064 | 0.6699 | 0.5338 | 0.5938 |
| CatBoost | 0.6698 ± 0.0228 | 0.8495 | 0.8076 | 0.6738 | 0.5344 | 0.5958 |
| Logistic Regression L1 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| Logistic Regression L2 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| Naive Bayes | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| SVM | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| MLPClassifier | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

## 2. Best Hyperparameters

| Model | Best Hyperparameters |
|---|---|
| Random Forest | n_estimators=900, max_depth=8, min_samples_split=25, min_samples_leaf=6, max_features=0.6, class_weight=balanced |
| Gradient Boosting | n_estimators=400, learning_rate=0.03, max_depth=2, min_samples_split=20, min_samples_leaf=6, max_features=0.8, subsample=0.7 |
| XGBoost | n_estimators=700, learning_rate=0.01, max_depth=4, min_child_weight=5, subsample=0.9, colsample_bytree=0.9, reg_lambda=1, reg_alpha=1 |
| CatBoost | iterations=400, learning_rate=0.02, depth=5, l2_leaf_reg=9, random_strength=0.5 |

## 3. Comparison Rules

1. Use the same training split and random state.
2. Use the same Stratified 5-Fold CV splits.
3. Use the same primary metric: PR-AUC.
4. Report all six evaluation metrics.
5. Do not use the test set for hyperparameter tuning or model selection.
6. Clearly distinguish fold-mean CV scores from pooled out-of-fold scores.
7. Record whether hyperparameters were selected using PR-AUC or another metric.

## 4. Final Selection

- Best PR-AUC model: PENDING
- Best ROC-AUC model: PENDING
- Best accuracy model: PENDING
- Best F1 model: PENDING
- Selected final model: PENDING

## 5. Final Test Evaluation

To be completed only after the team selects the final model.

- Test PR-AUC: PENDING
- Test ROC-AUC: PENDING
- Test accuracy: PENDING
- Test precision: PENDING
- Test recall: PENDING
- Test F1: PENDING
