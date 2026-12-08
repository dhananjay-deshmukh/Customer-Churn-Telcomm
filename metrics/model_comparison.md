# Individual Model Comparison - Customer Churn Prediction

## 1. Evaluation Setup

- Dataset: IBM Telco Customer Churn
- Training samples: 5,634
- Test samples: 1,409
- Train-test split: 80:20, stratified
- Random state: 42
- Cross-validation: Stratified 5-Fold
- Primary metric: PR-AUC (Average Precision)
- Test set was not used for hyperparameter tuning.

All results below are five-fold cross-validation means and standard deviations where available.

## 2. Model Performance

| Model | PR-AUC (Mean ± Std) | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | **0.6713 ± 0.0183** | **0.8504** | 0.8069 | 0.6722 | 0.5318 | 0.5935 |
| XGBoost | 0.6707 ± 0.0208 | 0.8491 | 0.8064 | 0.6699 | 0.5338 | 0.5938 |
| LightGBM | 0.6705 ± 0.0196 | 0.8502 | 0.8067 | 0.6716 | 0.5318 | 0.5933 |
| CatBoost | 0.6698 ± 0.0228 | 0.8495 | **0.8076** | **0.6738** | 0.5344 | 0.5958 |
| Random Forest V3 | 0.6673 ± 0.0213 | 0.8481 | 0.8025 | 0.6699 | 0.5064 | 0.5765 |
| Random Forest V2 | 0.6652 ± 0.0209 | 0.8466 | 0.7595 | 0.5321 | 0.7746 | **0.6308** |
| ExtraTrees | 0.6567 ± 0.0164 | 0.8418 | 0.7563 | 0.5284 | 0.7692 | 0.6262 |

PR-AUC (Average Precision) is the primary comparison metric. However, hyperparameter selection was not identical for every model: XGBoost and CatBoost configurations were selected using mean CV accuracy, while Random Forest V2, Random Forest V3, ExtraTrees, Gradient Boosting and LightGBM were selected using mean CV PR-AUC. The table reports CV means; standard deviations are shown for PR-AUC.

## 3. Best Hyperparameters

### Random Forest V2
- n_estimators: 900
- max_depth: 8
- min_samples_split: 25
- min_samples_leaf: 6
- max_features: 0.6
- class_weight: balanced

### Random Forest V3
- n_estimators: 700
- max_depth: 6
- min_samples_split: 25
- min_samples_leaf: 3
- max_features: 0.8
- max_samples: 0.6

### ExtraTrees
- n_estimators: 700
- max_depth: 8
- min_samples_split: 15
- min_samples_leaf: 3
- max_features: 0.5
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

### LightGBM
- n_estimators: 300
- learning_rate: 0.02
- max_depth: 4
- num_leaves: 10
- min_child_samples: 40
- subsample: 1.0
- colsample_bytree: 0.7
- reg_lambda: 9
- reg_alpha: 0.5

### CatBoost
- iterations: 400
- learning_rate: 0.02
- depth: 5
- l2_leaf_reg: 9
- random_strength: 0.5

## 4. Observations

1. Gradient Boosting currently has the highest individual CV PR-AUC at 0.6713.
2. XGBoost, LightGBM and CatBoost have very similar PR-AUC scores.
3. CatBoost has the highest CV accuracy and precision among these seven models.
4. Random Forest V2 has the highest recall and F1 among the listed default-threshold configurations, with lower precision and accuracy.
5. Random Forest V3 improves PR-AUC over Random Forest V2.
6. ExtraTrees has the lowest PR-AUC among the seven models in this comparison.
7. The PR-AUC standard deviations overlap substantially. Small differences in mean scores should not be interpreted as proof of statistically significant superiority.

## 5. Feature Engineering Experiments

- Tested tenure groups, service counts, internet/phone indicators and charge per service.
- Tested interaction features for Gradient Boosting and XGBoost.
- These experiments did not improve PR-AUC.
- The shared preprocessing pipeline was not modified.

## 6. Class Weighting, Sampling and Threshold Experiments

- Gradient Boosting with positive-class sample weight 2.0 achieved CV PR-AUC 0.6710 and F1 0.6418.
- SMOTENC experiments improved recall in some configurations but did not outperform the original Gradient Boosting PR-AUC.
- CatBoost and XGBoost class-weight experiments were also explored.
- Threshold experiments used out-of-fold training predictions.
- These experiments are exploratory and should be distinguished from the standard model comparison.
- Threshold selection requires independent validation before final deployment.

## 7. Current Individual Conclusion

Gradient Boosting is the current strongest individual candidate based on mean CV PR-AUC.

The difference between the leading models is small. The final team model should not be selected until the remaining team members' results are included.

The independent test set must remain untouched until the team-wide model-selection process is complete.

## 8. Saved Artifacts

Model files and metric metadata are stored in `models/`.

Detailed model-specific reports:
- `metrics/gradient_boosting.md`
- `metrics/random_forest.md`
- `metrics/catboost.md`
- `metrics/gb_threshold_experiment.md`
