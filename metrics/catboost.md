# CatBoost — Tuned Model

## Best Hyperparameters

- Iterations: 400
- Learning rate: 0.02
- Depth: 5
- L2 leaf regularization: 9
- Random strength: 0.5
- Loss function: Logloss
- Hyperparameter selection criterion: mean CV accuracy (not PR-AUC)

## 5-Fold Cross-Validation Results

| Metric | Mean | Std |
|---|---:|---:|
| PR-AUC (Primary) | 0.6698 | 0.0228 |
| ROC-AUC | 0.8495 | 0.0112 |
| Accuracy | 0.8076 | 0.0132 |
| Precision | 0.6738 | 0.0344 |
| Recall | 0.5344 | 0.0252 |
| F1-score | 0.5958 | 0.0266 |

## Observations

- Achieved 80.76% cross-validation accuracy, the highest among the models tested so far.
- PR-AUC of 0.6698 is slightly below the tuned Gradient Boosting model.
- Native categorical feature handling was used.
- Hyperparameters were selected using 30 randomized configurations and 5-fold cross-validation.
- The final model was trained on the complete training split.
- The test set was not used for model selection.
