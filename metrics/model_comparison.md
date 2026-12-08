
# Model Comparison - Customer Churn Prediction

## Evaluation setup

- Dataset: IBM Telco Customer Churn
- Training samples: 5,634
- Test samples: 1,409
- Train-test split: 80:20
- Random state: 42
- Cross-validation: Stratified 5-Fold
- Primary metric: PR-AUC (Average Precision)
- Test set was not used for hyperparameter tuning.

## 1. Model Performance

| Model | PR-AUC (Mean ± Std) | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest V2 | 0.6652 ± 0.0209 | 0.8466 | 0.7595 | 0.5321 | 0.7746 | 0.6308 |
| Gradient Boosting | **0.6713 ± 0.0183** | **0.8504** | 0.8069 | 0.6722 | 0.5318 | 0.5935 |
| XGBoost | 0.6707 ± 0.0208 | 0.8491 | 0.8064 | 0.6699 | 0.5338 | 0.5938 |
| CatBoost | 0.6698 ± 0.0228 | 0.8495 | **0.8076** | **0.6738** | 0.5344 | 0.5958 |

Note: Metrics are mean CV scores. PR-AUC is the primary selection metric.

## 2. Best Hyperparameters

### Random Forest

- n_estimators: 900
- max_depth: 8
- min_samples_split: 25
- min_samples_leaf: 6
- max_features: 0.6
- class_weight: balanced

### Gradient Boosting

- n_estimators: 400
- learning_rate: 0.03
- max_depth: 2
- min_samples_split: 20
- min_samples_leaf: 6
- max_features: 0.8
- subsample: 0.7

### XGBoost

- n_estimators: 700
- learning_rate: 0.01
- max_depth: 4
- min_child_weight: 5
- subsample: 0.9
- colsample_bytree: 0.9
- reg_lambda: 1
- reg_alpha: 1

### CatBoost

- iterations: 400
- learning_rate: 0.02
- depth: 5
- l2_leaf_reg: 9
- random_strength: 0.5

## 3. Observations

1. Gradient Boosting achieved the highest PR-AUC (0.6713) and ROC-AUC (0.8504).
2. CatBoost achieved the highest accuracy (80.76%) and precision (67.38%).
3. Random Forest V2 achieved the highest recall (77.46%), but its accuracy and precision were lower.
4. XGBoost performed similarly to Gradient Boosting, but did not outperform it on the primary metric.
5. CatBoost and XGBoost were competitive with Gradient Boosting, but their PR-AUC scores were slightly lower.

## 4. Feature Engineering Experiments

- Tested tenure groups, service counts, internet/phone indicators and charge per service.
- Tested interaction features for Gradient Boosting and XGBoost.
- These experiments did not improve PR-AUC.
- The shared preprocessing pipeline was not modified.

## 5. Threshold Experiments

Threshold experiments were conducted using out-of-fold training predictions.

- Gradient Boosting: threshold 0.49 gave accuracy 80.87% and F1 0.6034.
- CatBoost with class weight 1.5: threshold 0.43 gave F1 0.6377 and recall 72.71%.
- CatBoost with class weight 2.0 achieved CV F1 0.6379 at the default threshold.
- Threshold selection on the same OOF predictions is exploratory and requires independent validation before final deployment.

Threshold changes affect classification metrics but do not change PR-AUC or ROC-AUC.

## 6. Conclusion

Gradient Boosting is currently the strongest candidate based on the project's primary metric, PR-AUC.

CatBoost is a close alternative with slightly higher accuracy and precision.

Final model selection should consider the results from all team members, including Logistic Regression, Naive Bayes, SVM and MLP.

The final test set should remain untouched until the model-selection process is complete.
