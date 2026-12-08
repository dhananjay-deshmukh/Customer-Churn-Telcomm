
# Gradient Boosting – Threshold Experiment

## Objective
Investigate whether changing the default classification threshold (0.50) improves classification performance.

## Method
- Model: Tuned Gradient Boosting
- Hyperparameters selected through 5-fold CV
- Out-of-fold probabilities generated using training data only
- Same stratified 5-fold CV configuration (random_state=42)
- No test-set data used

## Results

### Default vs Accuracy-oriented threshold

| Metric | Threshold 0.50 | Threshold 0.49 |
|---|---:|---:|
| Accuracy | 0.8069 | 0.8087 |
| Precision | 0.6720 | 0.6705 |
| Recall | 0.5318 | 0.5485 |
| F1 | 0.5937 | 0.6034 |

### F1-oriented threshold

| Metric | Threshold 0.34 |
|---|---:|
| Accuracy | 0.7858 |
| Precision | 0.5767 |
| Recall | 0.7244 |
| F1 | 0.6422 |

## Threshold-independent metrics

- PR-AUC: 0.6686
- ROC-AUC: 0.8498

## Observations
- Threshold 0.49 gives the highest observed OOF accuracy.
- Threshold 0.34 gives the highest observed OOF F1 among tested thresholds.
- Lower thresholds increase recall but reduce precision and accuracy.
- Threshold selection should reflect the project's evaluation priorities.
- These are exploratory pooled OOF results, not independent test-set results.
- The selected threshold requires further validation before final reporting.
