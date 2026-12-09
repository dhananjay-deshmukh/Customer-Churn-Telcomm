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

### Multi-Layer Perceptron (MLP) — Jeevana Srinivasan

Two final MLP variants were selected after extensive hyperparameter experimentation using scikit-learn's `MLPClassifier`.

#### Experimental methodology

- Stratified 80:20 train-test split with `random_state=42`.
- Stratified five-fold cross-validation with `random_state=42`.
- StandardScaler for numerical features and OneHotEncoder for categorical features.
- Average Precision (AP) as the primary model selection metric.
- 154 hyperparameter configurations evaluated.
- 770 original cross-validation fits, 105 supplementary stability fits and 10 OOF evaluation fits.
- 66 experimental and diagnostic visualizations.
- No PCA, resampling or reserved test-set evaluation.

#### Final selected models

| Parameter | MLP L-BFGS | MLP SGD |
|---|---|---|
| Role | Primary | Secondary |
| Hidden layers | (8,) | (16,8) |
| Activation | ReLU | Tanh |
| Solver | L-BFGS | SGD |
| Alpha | 15.0 | 0.3 |
| Maximum iterations | 500 | 100 |
| Trainable parameters | 385 | 897 |
| Random state | 42 | 42 |

#### Official cross-validation results

| Metric | MLP L-BFGS | MLP SGD |
|---|---:|---:|
| Average Precision | 0.668019 | 0.667362 |
| AP standard deviation | 0.014588 | 0.014386 |
| ROC-AUC | 0.848275 | 0.848025 |
| Accuracy | 0.807953 | 0.807776 |
| Precision | 0.677664 | 0.664225 |
| Recall | 0.528428 | 0.559197 |
| F1-score | 0.593402 | 0.607005 |
| Brier score | 0.134001 | 0.134321 |
| Log loss | 0.413108 | 0.414214 |

L-BFGS was selected as the primary MLP model due to its superior ranking performance, probability quality, compact architecture and warning-free optimization. SGD was retained as a complementary model with higher recall and F1-score at its default classification threshold. Its validated iteration limit and associated convergence warnings are documented.

Both final models were trained on all 5,634 training observations. Serialization was verified by comparing predictions and probabilities before and after reloading the fitted pipelines.

#### Artifacts

- `notebooks/03_mlp_jeevana.ipynb`
- `models/mlp_lbfgs.joblib`
- `models/mlp_lbfgs_metadata.json`
- `models/mlp_sgd.joblib`
- `models/mlp_sgd_metadata.json`
- `metrics/jeevana.md`
- `results/mlp_*.csv`
- `results/mlp_*.json`
- `results/figures/mlp_*.png`

The reserved test partition of 1,409 observations remains available for the final team-wide evaluation.
