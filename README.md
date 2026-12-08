## SVM — Experimental Results

Four SVM kernels (Linear, RBF, Polynomial and Sigmoid)
were extensively evaluated using stratified five-fold
cross-validation, covering 126 hyperparameter tuning
configurations and 735 outer CV fits. All selected models
use balanced class weighting and probability estimation.

### Selected Hyperparameters

| Kernel | C | Gamma | Degree | coef0 |
|---|---:|---:|---:|---:|
| Linear | 0.01 | — | — | — |
| RBF | 10 | 0.001 | — | — |
| Polynomial | 0.5 | 0.01 | 3 | 0.5 |
| Sigmoid | 1 | 0.01 | — | -0.75 |

### Five-Fold Cross-Validation Results

| Metric | Linear | RBF | Polynomial | Sigmoid |
|---|---:|---:|---:|---:|
| PR-AUC (AP) | 0.6584 | 0.6595 | **0.6602** | 0.6601 |
| PR-AUC Std | 0.0170 | **0.0161** | 0.0168 | 0.0168 |
| ROC-AUC | 0.8416 | **0.8424** | 0.8418 | 0.8420 |
| Accuracy | 71.49% | 70.55% | **73.13%** | 72.54% |
| Precision | 47.87% | 46.93% | **49.62%** | 48.98% |
| Recall | 82.54% | **83.34%** | 81.47% | 81.81% |
| F1-score | 0.6058 | 0.6003 | **0.6166** | 0.6125 |

### Out-of-Fold Probability Performance

| Metric | Linear | RBF | Polynomial | Sigmoid |
|---|---:|---:|---:|---:|
| Probability AP | 0.6505 | 0.6326 | **0.6561** | 0.6550 |
| Probability ROC-AUC | 0.8402 | 0.8372 | 0.8409 | **0.8410** |
| Brier Score ↓ | 0.1398 | 0.1462 | **0.1376** | 0.1380 |
| Log Loss ↓ | 0.4298 | 0.4448 | **0.4253** | 0.4256 |

### Key Findings

Polynomial SVM achieves the highest selected mean CV AP,
accuracy and F1-score, while RBF achieves the highest recall.
All four tuned kernels demonstrate comparable ranking
performance, with no established statistical superiority.

### Deliverables

- [SVM Experimentation Notebook](notebooks/02_svm_jeevana.ipynb)
- [Detailed Experimental Metrics](metrics/jeevana.md)
- [Saved Model Pipelines and Metadata](models/)
- [Experimental Results](results/)
- [Performance Visualizations](results/figures/)

All four fitted pipelines have been serialized and verified.
No PCA or resampling was performed. The reserved 20% test
set remains unused pending final team-wide evaluation.
