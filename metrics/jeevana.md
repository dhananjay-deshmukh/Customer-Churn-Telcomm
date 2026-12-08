# Model Experimentation — Jeevana Srinivasan

## Experimental Setup

- Dataset: IBM Telco Customer Churn
- Training samples: 5,634
- Reserved test samples: 1,409 (unused)
- Train/test split: 80/20, stratified
- Random state: 42
- Cross-validation: Stratified 5-fold
- Primary metric: Average Precision (PR-AUC)
- Preprocessing: StandardScaler + OneHotEncoder
- Original features: 19
- Encoded features: 46
- PCA: Not used
- Resampling: Not used
- Scikit-learn: 1.6.1

## 1. Linear SVM

### Selected Hyperparameters

| Parameter | Value |
|---|---|
| Algorithm | SVC |
| Kernel | linear |
| C | 0.01 |
| Class weight | balanced |
| Probability | True |
| Random state | 42 |
| Tolerance | 0.001 |
| Max iterations | -1 |
| Shrinking | True |
| Cache size | 200 MB |

### Hyperparameter Experimentation

- C values: 0.001, 0.01, 0.1, 0.5, 1, 5, 10, 50, 100
- Class weights: balanced, None
- Grid search configurations: 18
- Probability-enabled shortlisted configurations: 3
- Total outer CV fits including baseline: 110

### Five-Fold Cross-Validation Results

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| average_precision | 0.6584 | 0.0170 |
| roc_auc | 0.8416 | 0.0095 |
| accuracy | 0.7149 | 0.0077 |
| precision | 0.4787 | 0.0076 |
| recall | 0.8254 | 0.0228 |
| f1 | 0.6058 | 0.0046 |


### Model Selection Rationale

- C=50 with balanced weighting achieved the highest
  initial grid search AP (0.6587), but required
  277.58 seconds per fold.
- C=0.01 with balanced weighting achieved nearly
  identical AP (0.6584), lower variability and
  substantially lower computational cost.
- C=0.001 with balanced weighting achieved better F1
  and lower AP variability, but slightly lower mean AP.
- Unweighted SVC achieved 80% accuracy but substantially
  lower recall.
- C=0.01 with balanced weighting was selected for
  its combination of AP, recall and efficiency.
- All five outer CV fits of the selected model converged.

### Key Observations

- Hyperparameter tuning improved AP from 0.6167
  to 0.6584 (approximately 6.76% relative improvement).
- Balanced class weighting improved churn recall
  at the expense of precision and accuracy.
- Large C values increased training time without
  meaningful improvement in AP.
- Similar training and validation scores indicated
  no obvious severe overfitting.

### Out-of-Fold Diagnostics

| Metric | Value |
|---|---:|
| Probability-based CV AP | 0.6584 |
| Probability-based CV AP Std | 0.0171 |
| Pooled OOF Probability AP | 0.6505 |
| Pooled OOF Probability ROC-AUC | 0.8402 |
| Brier Score | 0.1398 |
| Log Loss | 0.4298 |
| True Negatives | 2794 |
| False Positives | 1345 |
| False Negatives | 261 |
| True Positives | 1234 |

### Inference Policy

- Use predict() for the recall-oriented class prediction.
- Use predict_proba()[:, 1] for estimated churn risk.
- SVC predictions may differ from predictions based
  on a probability threshold of 0.5.
- The final operating threshold may be reconsidered
  based on retention intervention costs.

### Saved Model

- Pipeline: models/svm_linear.joblib
- Metadata: models/svm_linear.json
- Final training samples: 5634
- Support vectors: 3113
- Fit status: 0 (converged)
- Final fit time: 12.62 seconds
- Serialization and inference verification: PASSED

### Experimental Artifacts

- [Complete CV results](../results/svm_linear_cv_results.csv)
- [Hyperparameter summary](../results/svm_linear_summary.csv)
- [Baseline results](../results/svm_linear_baseline.csv)
- [Probability evaluation](../results/svm_linear_probability_summary.csv)
- [OOF metrics](../results/svm_linear_oof_metrics.csv)
- [Hyperparameter plots](../results/figures/svm_linear_hyperparameter_analysis.png)
- [Final diagnostic plots](../results/figures/svm_linear_final_diagnostics.png)

### Limitations

- Model selection and OOF diagnostics reuse the same
  cross-validation folds.
- Reported metrics are not independent test estimates.
- Predicted probabilities are imperfectly calibrated.
- The highest-AP initial grid candidate was not
  re-evaluated with probability=True due to fit cost.
- Reserved test data remains unused.

---


## 2. RBF SVM

### Selected Hyperparameters

| Parameter | Value |
|---|---|
| Algorithm | SVC |
| Kernel | rbf |
| C | 10 |
| Gamma | 0.001 |
| Class weight | balanced |
| Probability | True |
| Random state | 42 |
| Tolerance | 0.001 |
| Max iterations | -1 |
| Shrinking | True |
| Cache size | 200 MB |

### Hyperparameter Experimentation

Initial grid search:
- C: 0.01, 0.1, 1, 10
- Gamma: 0.001, 0.01, 0.1, scale
- Class weight: balanced
- Configurations: 16

Focused refinement:
- (C, gamma): (1, 0.003), (5, 0.001),
  (5, 0.003), (10, 0.0005), (10, 0.003),
  (20, 0.0005), (20, 0.001), (20, 0.003)
- Configurations: 8

Class-weight ablation:
- (C, gamma): (10, 0.001), (1, 0.01),
  (1, 0.001), (0.1, 0.01)
- Class weight: None
- Configurations: 4

Probability-enabled verification:
- Shortlisted configurations: 4
- Total tuning configurations: 28
- Total outer CV fits including baseline: 165

### Five-Fold Cross-Validation Results

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| average_precision | 0.6595 | 0.0161 |
| roc_auc | 0.8424 | 0.0099 |
| accuracy | 0.7055 | 0.0087 |
| precision | 0.4693 | 0.0085 |
| recall | 0.8334 | 0.0204 |
| f1 | 0.6003 | 0.0071 |


### Model Selection Rationale

- The baseline RBF model achieved AP 0.6065
  with a training-validation gap of 0.0762.
- Smaller gamma values produced smoother decision
  boundaries and improved validation performance.
- C=10, gamma=0.001 achieved the highest AP
  across all 28 tuning configurations.
- Focused refinement did not improve the
  highest observed AP.
- Balanced weighting improved recall, AP and F1
  across all four matched class-weight comparisons.
- Unweighted configurations achieved approximately
  80% accuracy but substantially lower recall.
- C=1, gamma=0.003 was a near-equivalent alternative
  with better F1, Brier score and generalization gap.
- The selected configuration prioritizes mean CV AP,
  consistent with the shared evaluation protocol.
- All selected probability-enabled CV folds converged.

### Key Observations

- Hyperparameter tuning improved AP from
  0.6065 to 0.6595 (approximately 8.74%).
- The training-validation AP gap decreased
  from 0.0762 to 0.0036.
- Large C and gamma values caused substantial
  overfitting.
- At C=10 and gamma=0.1, training AP was 0.8221
  but validation AP was only 0.5600.
- Balanced class weighting improved churn recall
  at the expense of accuracy and precision.

### Out-of-Fold Diagnostics

| Metric | Value |
|---|---:|
| Probability-based CV AP | 0.6591 |
| Probability-based CV AP Std | 0.0162 |
| Pooled OOF Decision AP | 0.6426 |
| Pooled OOF Probability AP | 0.6326 |
| Pooled OOF Probability ROC-AUC | 0.8372 |
| Brier Score | 0.1462 |
| Log Loss | 0.4448 |
| True Negatives | 2729 |
| False Positives | 1410 |
| False Negatives | 249 |
| True Positives | 1246 |

### Prediction Policy Comparison

| Metric | SVC predict() | Probability >= 0.5 |
|---|---:|---:|
| Accuracy | 0.7055 | 0.8000 |
| Precision | 0.4691 | 0.6264 |
| Recall | 0.8334 | 0.6100 |
| F1 | 0.6003 | 0.6181 |

- Default predict() is retained for recall-oriented
  classification.
- predict_proba()[:, 1] provides estimated churn risk.
- The two prediction policies differ on 1200
  out-of-fold observations.
- The operating threshold may be reconsidered
  based on retention intervention costs.

### Comparison with Linear SVM

| Metric | Linear SVM | RBF SVM |
|---|---:|---:|
| CV AP | 0.6584 | 0.6595 |
| CV AP Std | 0.0170 | 0.0161 |
| CV ROC-AUC | 0.8416 | 0.8424 |
| CV Accuracy | 0.7149 | 0.7055 |
| CV Precision | 0.4787 | 0.4693 |
| CV Recall | 0.8254 | 0.8334 |
| CV F1 | 0.6058 | 0.6003 |
| AP Generalization Gap | 0.0014 | 0.0036 |
| Pooled Probability AP | 0.6505 | 0.6326 |
| Brier Score | 0.1398 | 0.1462 |
| Log Loss | 0.4298 | 0.4448 |

RBF marginally improves mean CV AP and recall,
whereas Linear SVM provides better pooled probability
ranking, F1 and probability prediction quality.

The nonlinear RBF kernel has not demonstrated
a convincing overall advantage over Linear SVM.

### Saved Model

- Pipeline: models/svm_rbf.joblib
- Metadata: models/svm_rbf.json
- Training samples: 5634
- Encoded features: 46
- Support vectors: 3062
- Solver iterations: 4490
- Fit status: 0 (converged)
- Final fit time: 14.72 seconds
- Serialization verification: PASSED

### Experimental Artifacts

- [Initial CV results](../results/svm_rbf_cv_results.csv)
- [Initial grid summary](../results/svm_rbf_summary.csv)
- [Refinement CV results](../results/svm_rbf_refinement_cv_results.csv)
- [All configurations](../results/svm_rbf_all_experiments.csv)
- [Class-weight comparison](../results/svm_rbf_weight_comparison.csv)
- [Probability evaluation](../results/svm_rbf_probability_summary.csv)
- [OOF metrics](../results/svm_rbf_oof_metrics.csv)
- [Threshold comparison](../results/svm_rbf_threshold_comparison.csv)
- [Grid heatmaps](../results/figures/svm_rbf_grid_heatmaps.png)
- [All configurations plot](../results/figures/svm_rbf_all_configurations.png)
- [Generalization analysis](../results/figures/svm_rbf_generalization_analysis.png)
- [Class-weight analysis](../results/figures/svm_rbf_class_weight_analysis.png)
- [Final diagnostics](../results/figures/svm_rbf_final_diagnostics.png)
- [Linear vs RBF comparison](../results/figures/svm_rbf_linear_comparison.png)

### Limitations

- CV folds were reused for hyperparameter selection.
- OOF results are not independent test estimates.
- The AP improvement over Linear SVM is marginal.
- Statistical superiority has not been established.
- Probability estimates are imperfectly calibrated.
- The reserved test set remains unused.

---


## 3. Polynomial SVM

### Selected Hyperparameters

| Parameter | Value |
|---|---|
| Algorithm | SVC |
| Kernel | poly |
| C | 0.5 |
| Degree | 3 |
| Gamma | 0.01 |
| coef0 | 0.5 |
| Class weight | balanced |
| Probability | True |
| Random state | 42 |
| Tolerance | 0.001 |
| Max iterations | -1 |
| Shrinking | True |
| Cache size | 200 MB |

### Hyperparameter Experimentation

Initial screening:
- Degree and regularization: 9 configurations
- Kernel scaling: 8 configurations
- Lower-order contributions: 8 configurations
- Total initial configurations: 25
- Screening max_iter: 50000

Focused refinement:
- Configurations: 8
- Investigated C, gamma and coef0 around the
  leading quadratic and cubic configurations.

Class-weight ablation:
- Four matched unweighted configurations
- Compared AP, accuracy, precision, recall and F1.

Probability-enabled verification:
- Five shortlisted candidates
- max_iter=-1
- All 25 outer CV fits converged.

Total tuning configurations: 37
Total outer CV fits including baseline: 215

### Five-Fold Cross-Validation Results

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| average_precision | 0.6602 | 0.0168 |
| roc_auc | 0.8418 | 0.0104 |
| accuracy | 0.7313 | 0.0097 |
| precision | 0.4962 | 0.0113 |
| recall | 0.8147 | 0.0311 |
| f1 | 0.6166 | 0.0149 |


### Model Selection Rationale

The numerical winner was Candidate A:

- C=1, degree=2, gamma=0.01, coef0=1
- Mean CV AP: 0.6603

Candidate B was selected for deployment:

- C=0.5, degree=3, gamma=0.01, coef0=0.5
- Mean CV AP: 0.6602

| Metric | Candidate A | Candidate B |
|---|---:|---:|
| CV AP | 0.6603 | 0.6602 |
| AP Std | 0.0164 | 0.0168 |
| Probability AP | 0.6599 | 0.6601 |
| Accuracy | 0.7068 | 0.7313 |
| Precision | 0.4707 | 0.4962 |
| Recall | 0.8321 | 0.8147 |
| F1 | 0.6010 | 0.6166 |
| AP Gap | 0.0086 | 0.0049 |
| Brier Score | 0.1456 | 0.1376 |
| Log Loss | 0.4436 | 0.4253 |
| Mean Fit Time (s) | 5.7499 | 4.9034 |

Candidate B was preferred because its AP difference
was practically negligible while its F1, accuracy,
probability quality and generalization gap improved.

This was a pragmatic secondary-metric decision,
not a formally established statistical equivalence test.

### Key Experimental Observations

- Baseline Polynomial AP was 0.5921.
- Selected Polynomial AP improved to 0.6602.
- Generalization gap decreased from 0.0937 to 0.0049.
- Increasing polynomial degree at C=1, gamma=scale
  and coef0=0 increased training AP while decreasing
  validation AP.
- Degree 4 achieved an AP gap of 0.1657 in this setting.
- Positive coef0 improved AP in several tested settings.
- Small gamma with coef0=0 produced degenerate
  classification behaviour in several configurations.
- Balanced weighting improved AP, recall and F1 across
  the four matched class-weight comparisons.
- The highest-accuracy unweighted configuration
  achieved 80.30% accuracy but only 50.43% recall.
- All 37 tuning configurations converged.

### Out-of-Fold Diagnostics

| Metric | Value |
|---|---:|
| PR-AUC (Decision Score) | 0.6576 |
| PR-AUC (Probability) | 0.6561 |
| ROC-AUC (Probability) | 0.8409 |
| Accuracy | 0.7313 |
| Precision | 0.4961 |
| Recall | 0.8147 |
| F1 | 0.6167 |
| Brier Score | 0.1376 |
| Log Loss | 0.4253 |


### Confusion Matrix

| Actual / Predicted | No Churn | Churn |
|---|---:|---:|
| No Churn | 2902 | 1237 |
| Churn | 277 | 1218 |

### Prediction Policy Comparison

| Metric | SVC predict() | Probability >= 0.5 |
|---|---:|---:|
| Accuracy | 0.7313 | 0.8017 |
| Precision | 0.4961 | 0.6410 |
| Recall | 0.8147 | 0.5746 |
| F1 | 0.6167 | 0.6060 |
| TN | 2902 | 3658 |
| FP | 1237 | 481 |
| FN | 277 | 636 |
| TP | 1218 | 859 |

- The two prediction policies differ on 1115 observations.
- Default predict() is retained for recall-oriented
  classification.
- predict_proba()[:, 1] provides estimated churn risk.
- A probability threshold of 0.5 improves accuracy,
  but misses substantially more churners.

### Comparison with Linear and RBF SVM

| Metric | Linear | RBF | Polynomial |
|---|---:|---:|---:|
| CV AP | 0.6584 | 0.6595 | 0.6602 |
| CV AP Std | 0.0170 | 0.0161 | 0.0168 |
| CV ROC-AUC | 0.8416 | 0.8424 | 0.8418 |
| CV Accuracy | 0.7149 | 0.7055 | 0.7313 |
| CV Precision | 0.4787 | 0.4693 | 0.4962 |
| CV Recall | 0.8254 | 0.8334 | 0.8147 |
| CV F1 | 0.6058 | 0.6003 | 0.6166 |
| AP Gap | 0.0014 | 0.0036 | 0.0049 |
| Pooled Probability AP | 0.6505 | 0.6326 | 0.6561 |
| Pooled Probability ROC-AUC | 0.8402 | 0.8372 | 0.8409 |
| Brier Score | 0.1398 | 0.1462 | 0.1376 |
| Log Loss | 0.4298 | 0.4448 | 0.4253 |

Polynomial leads eight of the nine pooled OOF metrics
reported in the three-kernel comparison.

RBF retains the highest recall. The improvements in
mean CV AP are marginal and do not establish
statistical superiority.

### Saved Model


- Pipeline: models/svm_poly.joblib
- Metadata: models/svm_poly.json
- Training samples: 5634
- Encoded features: 46
- Support vectors: 3179
- Solver iterations: 3656
- Fit status: 0
- Final fit time: 14.09 seconds
- SHA-256: 5bfa8fdbdc022ebe92b515cc26d56266b1e9ceca964c4361b62fd8a8f6bca6cb
- Serialization verification: PASSED

### Experimental Artifacts

- [svm_poly_all_experiments.csv](../results/svm_poly_all_experiments.csv)
- [svm_poly_all_folds.csv](../results/svm_poly_all_folds.csv)
- [svm_poly_all_nonconverged.csv](../results/svm_poly_all_nonconverged.csv)
- [svm_poly_baseline.csv](../results/svm_poly_baseline.csv)
- [svm_poly_baseline_comparison.csv](../results/svm_poly_baseline_comparison.csv)
- [svm_poly_baseline_folds.csv](../results/svm_poly_baseline_folds.csv)
- [svm_poly_baseline_gap_comparison.csv](../results/svm_poly_baseline_gap_comparison.csv)
- [svm_poly_nonconverged.csv](../results/svm_poly_nonconverged.csv)
- [svm_poly_oof_metrics.csv](../results/svm_poly_oof_metrics.csv)
- [svm_poly_oof_predictions.csv](../results/svm_poly_oof_predictions.csv)
- [svm_poly_probability_folds.csv](../results/svm_poly_probability_folds.csv)
- [svm_poly_probability_metrics.csv](../results/svm_poly_probability_metrics.csv)
- [svm_poly_probability_summary.csv](../results/svm_poly_probability_summary.csv)
- [svm_poly_refinement_folds.csv](../results/svm_poly_refinement_folds.csv)
- [svm_poly_refinement_summary.csv](../results/svm_poly_refinement_summary.csv)
- [svm_poly_screening_folds.csv](../results/svm_poly_screening_folds.csv)
- [svm_poly_screening_summary.csv](../results/svm_poly_screening_summary.csv)
- [svm_poly_shortlisted.csv](../results/svm_poly_shortlisted.csv)
- [svm_poly_three_kernel_comparison.csv](../results/svm_poly_three_kernel_comparison.csv)
- [svm_poly_threshold_comparison.csv](../results/svm_poly_threshold_comparison.csv)
- [svm_poly_weight_comparison.csv](../results/svm_poly_weight_comparison.csv)
- [svm_poly_all_configurations.png](../results/figures/svm_poly_all_configurations.png)
- [svm_poly_class_weight_analysis.png](../results/figures/svm_poly_class_weight_analysis.png)
- [svm_poly_degree_heatmaps.png](../results/figures/svm_poly_degree_heatmaps.png)
- [svm_poly_final_diagnostics.png](../results/figures/svm_poly_final_diagnostics.png)
- [svm_poly_generalization_analysis.png](../results/figures/svm_poly_generalization_analysis.png)
- [svm_poly_hyperparameter_analysis.png](../results/figures/svm_poly_hyperparameter_analysis.png)
- [svm_poly_three_kernel_comparison.png](../results/figures/svm_poly_three_kernel_comparison.png)


### Limitations

- CV folds were reused for hyperparameter selection.
- OOF diagnostics are not independent test estimates.
- Candidate A remains the numerical AP winner.
- Candidate B was selected using secondary metrics.
- Statistical superiority has not been established.
- Probability estimates are imperfectly calibrated.
- The reserved test set remains unused.
- No PCA or resampling was performed.

---

