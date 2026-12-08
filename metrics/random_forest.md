# Random Forest Results

## Evaluation Setup
- Dataset: IBM Telco Customer Churn
- Training samples: 5634
- Testing samples: 1409
- Cross-validation: 5-fold StratifiedKFold
- Random state: 42
- Primary metric: PR-AUC (Average Precision)

## Best Hyperparameters

- n_estimators: 900
- max_depth: 8
- min_samples_split: 25
- min_samples_leaf: 6
- max_features: 0.6
- class_weight: balanced

## Cross-Validation Results

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| PR-AUC (Average Precision) | 0.6652 | 0.0209 |
| ROC-AUC | 0.8466 | 0.0100 |
| Accuracy | 0.7595 | 0.0124 |
| Precision | 0.5321 | 0.0162 |
| Recall | 0.7746 | 0.0322 |
| F1-score | 0.6308 | 0.0208 |

## Observations

1. The tuned Random Forest achieved a CV PR-AUC of 0.6652, improving over the baseline PR-AUC of 0.6040.
2. The model achieved 77.46% recall, indicating that it identifies a substantial proportion of actual churn customers.
3. The model has a precision of 53.21%, showing that some customers predicted to churn do not actually churn. This is a trade-off for higher recall.

## Saved Artifacts

- Model: `models/random_forest.joblib`
- Metrics: `models/random_forest.json`
