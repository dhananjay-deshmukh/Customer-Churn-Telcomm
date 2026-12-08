# Gradient Boosting Results

## Evaluation Setup
- Dataset: IBM Telco Customer Churn
- Training samples: 5634
- Testing samples: 1409
- Cross-validation: 5-fold StratifiedKFold
- Random state: 42
- Primary metric: PR-AUC (Average Precision)

## Best Hyperparameters

- n_estimators: 400
- learning_rate: 0.03
- max_depth: 2
- min_samples_split: 20
- min_samples_leaf: 6
- subsample: 0.7
- max_features: 0.8

## Cross-Validation Results

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| PR-AUC (Average Precision) | 0.6713 | 0.0183 |
| ROC-AUC | 0.8504 | 0.0124 |
| Accuracy | 0.8069 | 0.0127 |
| Precision | 0.6722 | 0.0310 |
| Recall | 0.5318 | 0.0318 |
| F1-score | 0.5935 | 0.0291 |

## Observations

1. Tuned Gradient Boosting achieved a CV PR-AUC of 0.6713, improving over its baseline PR-AUC of 0.6690.
2. It currently has the highest PR-AUC among our tested Random Forest and Gradient Boosting configurations.
3. The model achieves 80.69% accuracy and 67.22% precision, but recall is relatively lower at 53.18%.

## Saved Artifacts

- Model: `models/gradient_boosting.joblib`
- Metrics: `models/gradient_boosting.json`
