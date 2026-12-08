# Team Model Comparison - Customer Churn Prediction

## Evaluation Setup

- Dataset: IBM Telco Customer Churn
- Training samples: 5,634
- Test samples: 1,409
- Train-test split: 80:20, stratified
- Random state: 42
- Cross-validation: Stratified 5-Fold
- Primary comparison metric: PR-AUC (Average Precision)
- Hyperparameter selection criteria differ by model; XGBoost and CatBoost used mean CV accuracy, while the other five completed models used mean CV PR-AUC.
- Test set must remain untouched during model selection.

The results below are individual model cross-validation results. They are not final team-wide results.

## 1. Model Performance

| Model | PR-AUC (Mean ± Std) | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.6713 ± 0.0183 | 0.8504 | 0.8069 | 0.6722 | 0.5318 | 0.5935 |
| XGBoost | 0.6707 ± 0.0208 | 0.8491 | 0.8064 | 0.6699 | 0.5338 | 0.5938 |
| LightGBM | 0.6705 ± 0.0196 | 0.8502 | 0.8067 | 0.6716 | 0.5318 | 0.5933 |
| CatBoost | 0.6698 ± 0.0228 | 0.8495 | 0.8076 | 0.6738 | 0.5344 | 0.5958 |
| Random Forest V3 | 0.6673 ± 0.0213 | 0.8481 | 0.8025 | 0.6699 | 0.5064 | 0.5765 |
| Random Forest V2 | 0.6652 ± 0.0209 | 0.8466 | 0.7595 | 0.5321 | 0.7746 | 0.6308 |
| ExtraTrees | 0.6567 ± 0.0164 | 0.8418 | 0.7563 | 0.5284 | 0.7692 | 0.6262 |
| Logistic Regression L1 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| Logistic Regression L2 | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| Naive Bayes | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| SVM | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |
| MLPClassifier | PENDING | PENDING | PENDING | PENDING | PENDING | PENDING |

Note:
- PR-AUC is the primary comparison metric.
- The reported values are cross-validation means; PR-AUC standard deviations are also shown.
- The leading models have close scores, with overlapping standard deviations.
- The results should not be interpreted as proof of statistically significant superiority.

## 2. Best Hyperparameters

| Model | Best Hyperparameters |
|---|---|
| Random Forest V2 | n_estimators=900, max_depth=8, min_samples_split=25, min_samples_leaf=6, max_features=0.6, class_weight=balanced |
| Random Forest V3 | n_estimators=700, max_depth=6, min_samples_split=25, min_samples_leaf=3, max_features=0.8, max_samples=0.6 |
| ExtraTrees | n_estimators=700, max_depth=8, min_samples_split=15, min_samples_leaf=3, max_features=0.5, class_weight=balanced |
| Gradient Boosting | n_estimators=400, learning_rate=0.03, max_depth=2, min_samples_split=20, min_samples_leaf=6, max_features=0.8, subsample=0.7 |
| XGBoost | n_estimators=700, learning_rate=0.01, max_depth=4, min_child_weight=5, subsample=0.9, colsample_bytree=0.9, reg_lambda=1, reg_alpha=1 |
| LightGBM | n_estimators=300, learning_rate=0.02, max_depth=4, num_leaves=10, min_child_samples=40, subsample=1.0, colsample_bytree=0.7, reg_lambda=9, reg_alpha=0.5 |
| CatBoost | iterations=400, learning_rate=0.02, depth=5, l2_leaf_reg=9, random_strength=0.5 |
| Logistic Regression L1 | PENDING |
| Logistic Regression L2 | PENDING |
| Naive Bayes | PENDING |
| SVM | PENDING |
| MLPClassifier | PENDING |

## 3. Comparison Rules

1. Use the same training split and random state.
2. Use the same Stratified 5-Fold CV splits.
3. Use the same primary metric: PR-AUC.
4. Report all six evaluation metrics.
5. Do not use the test set for hyperparameter tuning or model selection.
6. Clearly distinguish fold-mean CV scores from pooled out-of-fold scores.
7. Record whether hyperparameters were selected using PR-AUC or another metric.
8. Clearly document preprocessing and any class weighting or resampling.
9. Keep threshold-based experiments separate from standard model comparisons.

## 4. Current Individual Model Observations

- Gradient Boosting currently has the highest individual mean CV PR-AUC.
- XGBoost, LightGBM and CatBoost have similar PR-AUC results.
- CatBoost has the highest accuracy and precision among the seven completed models.
- Random Forest V2 has the highest recall and F1 among the listed default-threshold configurations.
- Random Forest V3 improves PR-AUC over Random Forest V2.
- ExtraTrees has the lowest PR-AUC among the seven completed models.
- The final model should be selected only after all team members' results are integrated.

## 5. Final Selection

- Best PR-AUC model: PENDING
- Best ROC-AUC model: PENDING
- Best accuracy model: PENDING
- Best precision model: PENDING
- Best recall model: PENDING
- Best F1 model: PENDING
- Selected final model: PENDING
- Reason for final selection: PENDING

## 6. Final Test Evaluation

To be completed only after the team selects the final model.

- Test PR-AUC: PENDING
- Test ROC-AUC: PENDING
- Test accuracy: PENDING
- Test precision: PENDING
- Test recall: PENDING
- Test F1: PENDING
