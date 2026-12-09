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


## 4. Sigmoid SVM

### Selected Hyperparameters

| Parameter | Value |
| --- | --- |
| kernel | sigmoid |
| C | 1.0000 |
| gamma | 0.0100 |
| coef0 | -0.7500 |
| class_weight | balanced |
| probability | True |
| random_state | 42 |
| max_iter | -1 |


### Hyperparameter Experimentation

| Experiment | Configurations | Outer CV Fits |
|---|---:|---:|
| Baseline | 1 | 5 |
| Regularization and scaling (new) | 15 | 75 |
| Kernel offset | 16 | 80 |
| Focused refinement | 8 | 40 |
| Class-weight ablation | 4 | 20 |
| Probability-enabled verification | 5 | 25 |

- Unique configurations before probability verification: 44
- New tuning configurations excluding baseline: 43
- Total outer CV fits: 245
- Screening max_iter: 50000
- Final max_iter: -1
- All screening configurations converged.
- All probability-enabled configurations converged.

### Baseline Results

| Metric | Validation Mean | Validation Std | Training Mean | Generalization Gap |
| --- | --- | --- | --- | --- |
| average_precision | 0.5299 | 0.0229 | 0.5263 | -0.0035 |
| roc_auc | 0.7124 | 0.0155 | 0.7114 | -0.0010 |
| accuracy | 0.6631 | 0.0063 | 0.6608 | -0.0024 |
| precision | 0.4151 | 0.0058 | 0.4122 | -0.0029 |
| recall | 0.6582 | 0.0207 | 0.6537 | -0.0045 |
| f1 | 0.5090 | 0.0073 | 0.5056 | -0.0034 |


### Complete Hyperparameter Screening and Refinement

| Rank | C | gamma | coef0 | Class Weight | PR-AUC Mean | PR-AUC Std | ROC-AUC | Accuracy | Precision | Recall | F1 | Train PR-AUC | PR-AUC Gap | Fit Time (s) | Converged | Experiment |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.0000 | 0.02 | -1.0000 | balanced | 0.6603 | 0.0162 | 0.8424 | 0.7185 | 0.4823 | 0.8187 | 0.6068 | 0.6680 | 0.0077 | 2.7704 | True | Focused Fine-Tuning |
| 2 | 1.0000 | 0.01 | -0.7500 | balanced | 0.6601 | 0.0168 | 0.8420 | 0.7254 | 0.4898 | 0.8181 | 0.6125 | 0.6625 | 0.0025 | 2.2446 | True | Focused Fine-Tuning |
| 3 | 2.0000 | 0.01 | -1.0000 | balanced | 0.6599 | 0.0161 | 0.8422 | 0.7196 | 0.4835 | 0.8207 | 0.6083 | 0.6647 | 0.0048 | 3.2834 | True | Focused Fine-Tuning |
| 4 | 1.0000 | 0.01 | -1.0000 | balanced | 0.6593 | 0.0166 | 0.8418 | 0.7322 | 0.4973 | 0.8167 | 0.6180 | 0.6618 | 0.0026 | 2.8683 | True | Kernel Offset |
| 5 | 1.0000 | 0.01 | -0.5000 | balanced | 0.6592 | 0.0163 | 0.8419 | 0.7204 | 0.4844 | 0.8201 | 0.6088 | 0.6622 | 0.0030 | 2.2616 | True | Kernel Offset |
| 6 | 2.0000 | 0.005 | -0.5000 | balanced | 0.6589 | 0.0167 | 0.8418 | 0.7201 | 0.4840 | 0.8214 | 0.6089 | 0.6612 | 0.0023 | 2.2436 | True | Focused Fine-Tuning |
| 7 | 10.0000 | 0.001 | 0.0000 | balanced | 0.6583 | 0.0170 | 0.8416 | 0.7151 | 0.4789 | 0.8254 | 0.6059 | 0.6598 | 0.0015 | 2.1506 | True | Regularization and Scaling |
| 8 | 10.0000 | 0.001 | -0.5000 | balanced | 0.6581 | 0.0165 | 0.8416 | 0.7199 | 0.4838 | 0.8221 | 0.6090 | 0.6598 | 0.0017 | 2.2392 | True | Kernel Offset |
| 9 | 0.5000 | 0.01 | -1.0000 | balanced | 0.6577 | 0.0152 | 0.8410 | 0.7362 | 0.5020 | 0.8114 | 0.6201 | 0.6598 | 0.0021 | 3.3335 | True | Focused Fine-Tuning |
| 10 | 1.0000 | 0.01 | -1.5000 | balanced | 0.6577 | 0.0154 | 0.8408 | 0.7355 | 0.5012 | 0.8120 | 0.6197 | 0.6596 | 0.0019 | 2.5699 | True | Focused Fine-Tuning |
| 11 | 10.0000 | 0.001 | 0.5000 | balanced | 0.6576 | 0.0172 | 0.8414 | 0.7204 | 0.4844 | 0.8221 | 0.6094 | 0.6590 | 0.0014 | 2.2385 | True | Kernel Offset |
| 12 | 10.0000 | 0.001 | -1.0000 | balanced | 0.6575 | 0.0163 | 0.8412 | 0.7331 | 0.4984 | 0.8194 | 0.6196 | 0.6591 | 0.0016 | 2.4083 | True | Kernel Offset |
| 13 | 1.0000 | 0.005 | -1.0000 | balanced | 0.6575 | 0.0154 | 0.8409 | 0.7364 | 0.5022 | 0.8140 | 0.6210 | 0.6588 | 0.0013 | 2.9730 | True | Focused Fine-Tuning |
| 14 | 1.0000 | 0.01 | 0.0000 | balanced | 0.6574 | 0.0172 | 0.8414 | 0.7146 | 0.4784 | 0.8261 | 0.6057 | 0.6582 | 0.0008 | 2.2156 | True | Regularization and Scaling |
| 15 | 10.0000 | 0.001 | 1.0000 | balanced | 0.6571 | 0.0165 | 0.8411 | 0.7331 | 0.4984 | 0.8187 | 0.6194 | 0.6585 | 0.0015 | 2.8197 | True | Kernel Offset |
| 16 | 0.1000 | 0.01 | 0.0000 | balanced | 0.6550 | 0.0147 | 0.8396 | 0.7331 | 0.4983 | 0.8154 | 0.6184 | 0.6549 | -0.0001 | 2.3279 | True | Regularization and Scaling |
| 17 | 10.0000 | 0.0001 | 0.0000 | balanced | 0.6550 | 0.0145 | 0.8396 | 0.7330 | 0.4983 | 0.8154 | 0.6184 | 0.6551 | 0.0001 | 2.2217 | True | Regularization and Scaling |
| 18 | 1.0000 | 0.001 | 0.0000 | balanced | 0.6550 | 0.0144 | 0.8396 | 0.7330 | 0.4983 | 0.8154 | 0.6184 | 0.6551 | 0.0001 | 2.8838 | True | Regularization and Scaling |
| 19 | 1.0000 | 0.01 | -1.0000 | None | 0.6546 | 0.0144 | 0.8378 | 0.8012 | 0.6664 | 0.5037 | 0.5733 | 0.6576 | 0.0030 | 1.8221 | True | Class-Weight Ablation |
| 20 | 1.0000 | 0.01 | -2.0000 | balanced | 0.6545 | 0.0136 | 0.8388 | 0.7334 | 0.4988 | 0.8161 | 0.6190 | 0.6545 | -0.0000 | 3.2471 | True | Focused Fine-Tuning |
| 21 | 1.0000 | 0.01 | -0.5000 | None | 0.6543 | 0.0149 | 0.8377 | 0.8014 | 0.6612 | 0.5177 | 0.5803 | 0.6577 | 0.0034 | 1.5030 | True | Class-Weight Ablation |
| 22 | 1.0000 | 0.001 | 0.5000 | balanced | 0.6542 | 0.0139 | 0.8392 | 0.7300 | 0.4949 | 0.8181 | 0.6166 | 0.6534 | -0.0008 | 2.5920 | True | Kernel Offset |
| 23 | 1.0000 | 0.001 | -0.5000 | balanced | 0.6542 | 0.0141 | 0.8392 | 0.7302 | 0.4951 | 0.8174 | 0.6165 | 0.6536 | -0.0006 | 2.3560 | True | Kernel Offset |
| 24 | 10.0000 | 0.001 | 0.0000 | None | 0.6532 | 0.0158 | 0.8372 | 0.7998 | 0.6518 | 0.5291 | 0.5837 | 0.6552 | 0.0020 | 1.5283 | True | Class-Weight Ablation |
| 25 | 10.0000 | 0.001 | -1.0000 | None | 0.6530 | 0.0153 | 0.8376 | 0.8019 | 0.6638 | 0.5151 | 0.5796 | 0.6552 | 0.0021 | 1.7556 | True | Class-Weight Ablation |
| 26 | 1.0000 | 0.01 | 1.0000 | balanced | 0.6530 | 0.0177 | 0.8396 | 0.7311 | 0.4961 | 0.8161 | 0.6169 | 0.6530 | 0.0000 | 2.8653 | True | Kernel Offset |
| 27 | 10.0000 | 0.01 | -1.0000 | balanced | 0.6529 | 0.0156 | 0.8419 | 0.7084 | 0.4722 | 0.8308 | 0.6019 | 0.6670 | 0.0141 | 2.4614 | True | Kernel Offset |
| 28 | 1.0000 | 0.001 | -1.0000 | balanced | 0.6506 | 0.0132 | 0.8373 | 0.7268 | 0.4913 | 0.8147 | 0.6128 | 0.6501 | -0.0005 | 3.2410 | True | Kernel Offset |
| 29 | 1.0000 | 0.001 | 1.0000 | balanced | 0.6505 | 0.0132 | 0.8372 | 0.7259 | 0.4903 | 0.8154 | 0.6122 | 0.6500 | -0.0005 | 3.1727 | True | Kernel Offset |
| 30 | 1.0000 | 0.01 | 0.5000 | balanced | 0.6496 | 0.0197 | 0.8385 | 0.7219 | 0.4859 | 0.8207 | 0.6102 | 0.6498 | 0.0002 | 2.6002 | True | Kernel Offset |
| 31 | 10.0000 | 0.01 | -0.5000 | balanced | 0.6493 | 0.0151 | 0.8416 | 0.7070 | 0.4709 | 0.8341 | 0.6018 | 0.6619 | 0.0126 | 2.2672 | True | Kernel Offset |
| 32 | 0.0100 | scale | 0.0000 | balanced | 0.6492 | 0.0138 | 0.8403 | 0.7176 | 0.4817 | 0.8415 | 0.6126 | 0.6489 | -0.0003 | 3.1231 | True | Regularization and Scaling |
| 33 | 0.0100 | 0.0001 | 0.0000 | balanced | 0.6428 | 0.0125 | 0.8338 | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.6422 | -0.0006 | 4.5933 | True | Regularization and Scaling |
| 34 | 0.1000 | 0.0001 | 0.0000 | balanced | 0.6428 | 0.0125 | 0.8338 | 0.3591 | 0.2122 | 0.8000 | 0.3355 | 0.6422 | -0.0006 | 3.4824 | True | Regularization and Scaling |
| 35 | 0.0100 | 0.001 | 0.0000 | balanced | 0.6428 | 0.0125 | 0.8338 | 0.7346 | 0.0000 | 0.0000 | 0.0000 | 0.6422 | -0.0006 | 5.1850 | True | Regularization and Scaling |
| 36 | 0.0100 | 0.01 | 0.0000 | balanced | 0.6427 | 0.0124 | 0.8338 | 0.6757 | 0.4430 | 0.8602 | 0.5847 | 0.6420 | -0.0007 | 3.5811 | True | Regularization and Scaling |
| 37 | 1.0000 | 0.0001 | 0.0000 | balanced | 0.6426 | 0.0126 | 0.8337 | 0.6771 | 0.4439 | 0.8555 | 0.5844 | 0.6420 | -0.0006 | 3.4500 | True | Regularization and Scaling |
| 38 | 0.1000 | 0.001 | 0.0000 | balanced | 0.6425 | 0.0126 | 0.8337 | 0.6771 | 0.4439 | 0.8555 | 0.5844 | 0.6420 | -0.0006 | 3.4531 | True | Regularization and Scaling |
| 39 | 10.0000 | 0.01 | 0.0000 | balanced | 0.6323 | 0.0239 | 0.8351 | 0.7148 | 0.4786 | 0.8261 | 0.6058 | 0.6252 | -0.0071 | 2.4143 | True | Regularization and Scaling |
| 40 | 0.1000 | scale | 0.0000 | balanced | 0.5576 | 0.0305 | 0.7552 | 0.7141 | 0.4727 | 0.6716 | 0.5547 | 0.5568 | -0.0008 | 2.6208 | True | Regularization and Scaling |
| 41 | 1.0000 | scale | 0.0000 | balanced | 0.5299 | 0.0229 | 0.7124 | 0.6631 | 0.4151 | 0.6582 | 0.5090 | 0.5263 | -0.0035 | 1.3033 | True | Regularization and Scaling |
| 42 | 10.0000 | scale | 0.0000 | balanced | 0.5269 | 0.0236 | 0.7092 | 0.6537 | 0.4063 | 0.6609 | 0.5031 | 0.5232 | -0.0036 | 1.4118 | True | Regularization and Scaling |
| 43 | 10.0000 | 0.01 | 1.0000 | balanced | 0.5214 | 0.0351 | 0.7615 | 0.7020 | 0.4600 | 0.7017 | 0.5554 | 0.5130 | -0.0084 | 2.1622 | True | Kernel Offset |
| 44 | 10.0000 | 0.01 | 0.5000 | balanced | 0.5016 | 0.0347 | 0.7611 | 0.6968 | 0.4545 | 0.7057 | 0.5526 | 0.4937 | -0.0078 | 2.4188 | True | Kernel Offset |


### Probability-Enabled Candidate Comparison

| Candidate | C | gamma | coef0 | Class Weight | CV average_precision Mean | CV average_precision Std | CV accuracy Mean | CV recall Mean | CV f1 Mean | Probability AP Mean | Brier Score Mean | Log Loss Mean | PR-AUC Gap | Mean Fit Time (s) | Converged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Candidate_A | 1.0000 | 0.0200 | -1.0000 | balanced | 0.6603 | 0.0162 | 0.7185 | 0.8187 | 0.6068 | 0.6602 | 0.1397 | 0.4301 | 0.0077 | 8.5677 | True |
| Candidate_B | 1.0000 | 0.0100 | -0.7500 | balanced | 0.6601 | 0.0168 | 0.7254 | 0.8181 | 0.6125 | 0.6600 | 0.1380 | 0.4256 | 0.0025 | 7.7058 | True |
| Candidate_C | 1.0000 | 0.0100 | -1.0000 | balanced | 0.6593 | 0.0166 | 0.7322 | 0.8167 | 0.6180 | 0.6593 | 0.1374 | 0.4244 | 0.0026 | 7.7910 | True |
| Candidate_D | 1.0000 | 0.0050 | -1.0000 | balanced | 0.6575 | 0.0154 | 0.7364 | 0.8140 | 0.6210 | 0.6574 | 0.1370 | 0.4234 | 0.0013 | 8.4098 | True |
| Candidate_E | 1.0000 | 0.0100 | -1.0000 | None | 0.6546 | 0.0144 | 0.8012 | 0.5037 | 0.5733 | 0.6546 | 0.1381 | 0.4276 | 0.0030 | 6.4004 | True |


### Selected Model — Five-Fold Cross-Validation

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| average_precision | 0.6601 | 0.0168 |
| roc_auc | 0.8420 | 0.0100 |
| accuracy | 0.7254 | 0.0097 |
| precision | 0.4898 | 0.0108 |
| recall | 0.8181 | 0.0292 |
| f1 | 0.6125 | 0.0124 |


### Model Selection Rationale

- Average Precision was the primary hyperparameter selection metric.
- Candidate A achieved the highest numerical mean CV Average Precision.
- Candidate B was selected as a pragmatic near-tie, with an absolute AP difference of 0.000183.
- Candidate B improved accuracy, precision and F1 relative to Candidate A while retaining approximately the same recall.
- Candidate B achieved a smaller observed training-validation AP gap.
- Candidate B achieved lower Brier score and log loss than Candidate A.
- Candidate B had the lowest observed mean probability-enabled fit time among the balanced shortlisted configurations.
- Candidates C and D provided further secondary metric improvements but sacrificed more primary Average Precision.
- Balanced class weighting was retained because it improved AP, recall and F1 across all four matched class-weight comparisons.
- Probability estimation was enabled to support customer churn risk profiling.
- Default SVC predict() was retained for binary classification because it identifies more churners than probability thresholding at 0.5.


### Key Experimental Observations

- Baseline AP was 0.5299.
- Initial screening improved the best AP to 0.6593.
- Focused refinement improved the best AP to 0.6603.
- The selected Candidate B achieved AP of 0.6601.
- Default gamma performed poorly at moderate and large C.
- Smaller gamma values produced competitive configurations.
- Similar C × gamma products produced nearly identical
  results for several small-gamma zero-offset settings.
- This is consistent with approximately linear kernel
  behaviour, although approximation error was not measured.
- Negative kernel offsets improved AP in several settings.
- The best controlled offset was -0.75 at C=1, gamma=0.01.
- Balanced weighting improved AP, recall and F1 in all
  four matched class-weight comparisons.
- Candidate A remained the numerical AP winner.
- Candidate B provided a pragmatic near-tie with improved
  secondary metrics and probability quality.
- No formal statistical equivalence was established.

### Class-Weight Ablation Results

| C | gamma | coef0 | Metric | Balanced | Unweighted | Balanced Converged | Unweighted Converged | Difference (Balanced - Unweighted) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1.0000 | 0.0100 | -1.0000 | PR-AUC Mean | 0.6593 | 0.6546 | True | True | 0.0047 |
| 1.0000 | 0.0100 | -1.0000 | ROC-AUC | 0.8418 | 0.8378 | True | True | 0.0040 |
| 1.0000 | 0.0100 | -1.0000 | Accuracy | 0.7322 | 0.8012 | True | True | -0.0690 |
| 1.0000 | 0.0100 | -1.0000 | Precision | 0.4973 | 0.6664 | True | True | -0.1692 |
| 1.0000 | 0.0100 | -1.0000 | Recall | 0.8167 | 0.5037 | True | True | 0.3130 |
| 1.0000 | 0.0100 | -1.0000 | F1 | 0.6180 | 0.5733 | True | True | 0.0447 |
| 1.0000 | 0.0100 | -0.5000 | PR-AUC Mean | 0.6592 | 0.6543 | True | True | 0.0049 |
| 1.0000 | 0.0100 | -0.5000 | ROC-AUC | 0.8419 | 0.8377 | True | True | 0.0042 |
| 1.0000 | 0.0100 | -0.5000 | Accuracy | 0.7204 | 0.8014 | True | True | -0.0809 |
| 1.0000 | 0.0100 | -0.5000 | Precision | 0.4844 | 0.6612 | True | True | -0.1768 |
| 1.0000 | 0.0100 | -0.5000 | Recall | 0.8201 | 0.5177 | True | True | 0.3023 |
| 1.0000 | 0.0100 | -0.5000 | F1 | 0.6088 | 0.5803 | True | True | 0.0285 |
| 10.0000 | 0.0010 | 0.0000 | PR-AUC Mean | 0.6583 | 0.6532 | True | True | 0.0051 |
| 10.0000 | 0.0010 | 0.0000 | ROC-AUC | 0.8416 | 0.8372 | True | True | 0.0044 |
| 10.0000 | 0.0010 | 0.0000 | Accuracy | 0.7151 | 0.7998 | True | True | -0.0847 |
| 10.0000 | 0.0010 | 0.0000 | Precision | 0.4789 | 0.6518 | True | True | -0.1729 |
| 10.0000 | 0.0010 | 0.0000 | Recall | 0.8254 | 0.5291 | True | True | 0.2963 |
| 10.0000 | 0.0010 | 0.0000 | F1 | 0.6059 | 0.5837 | True | True | 0.0223 |
| 10.0000 | 0.0010 | -1.0000 | PR-AUC Mean | 0.6575 | 0.6530 | True | True | 0.0045 |
| 10.0000 | 0.0010 | -1.0000 | ROC-AUC | 0.8412 | 0.8376 | True | True | 0.0036 |
| 10.0000 | 0.0010 | -1.0000 | Accuracy | 0.7331 | 0.8019 | True | True | -0.0689 |
| 10.0000 | 0.0010 | -1.0000 | Precision | 0.4984 | 0.6638 | True | True | -0.1654 |
| 10.0000 | 0.0010 | -1.0000 | Recall | 0.8194 | 0.5151 | True | True | 0.3043 |
| 10.0000 | 0.0010 | -1.0000 | F1 | 0.6196 | 0.5796 | True | True | 0.0399 |


### Fold-Wise Probability Metrics

| Fold | Probability PR-AUC | Probability ROC-AUC | Brier Score | Log Loss |
| --- | --- | --- | --- | --- |
| 1.0000 | 0.6400 | 0.8386 | 0.1386 | 0.4259 |
| 2.0000 | 0.6437 | 0.8288 | 0.1436 | 0.4367 |
| 3.0000 | 0.6818 | 0.8393 | 0.1387 | 0.4304 |
| 4.0000 | 0.6763 | 0.8594 | 0.1319 | 0.4095 |
| 5.0000 | 0.6582 | 0.8440 | 0.1370 | 0.4254 |


### Pooled Out-of-Fold Metrics

| Metric | Value |
| --- | --- |
| PR-AUC (Decision Score) | 0.6568 |
| PR-AUC (Probability) | 0.6550 |
| ROC-AUC (Probability) | 0.8410 |
| Accuracy | 0.7254 |
| Precision | 0.4896 |
| Recall | 0.8181 |
| F1 | 0.6126 |
| Brier Score | 0.1380 |
| Log Loss | 0.4256 |


### Confusion Matrix

| Actual / Predicted | No Churn | Churn |
|---|---:|---:|
| No Churn | 2864 | 1275 |
| Churn | 272 | 1223 |

### Prediction Policy Comparison

| Prediction Method | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SVC predict() | 0.7254 | 0.4896 | 0.8181 | 0.6126 | 2864 | 1275 | 272 | 1223 |
| Probability >= 0.5 | 0.8021 | 0.6420 | 0.5746 | 0.6064 | 3660 | 479 | 636 | 859 |


- Default SVC predict() is retained for binary classification.
- predict_proba()[:, 1] is used for estimated churn risk.
- The two prediction policies differ on 1160 observations.
- A probability threshold of 0.5 increases accuracy but
  misses 364 additional churners.
- The default classification rule is preferred for the
  current recall-oriented retention profiling policy.

### Final Training and Saved Model



- Pipeline: models/svm_sigmoid.joblib
- Metadata: models/svm_sigmoid.json
- Training samples: 5634
- Original features: 19
- Encoded features: 46
- Solver iterations: 3623
- Support vectors: 3152
- Support vectors per class: [2311, 841]
- Fit status: 0
- Final fit time: 19.72 seconds
- Model size: 127,072 bytes
- SHA-256: 90ab8041641b498131ac2c457fab8170a63e502e943db7afd39c64374a49b591
- Serialization verification: PASSED

### Experimental Artifacts

- [svm_sigmoid_all_experiments.csv](../results/svm_sigmoid_all_experiments.csv)
- [svm_sigmoid_all_folds.csv](../results/svm_sigmoid_all_folds.csv)
- [svm_sigmoid_all_nonconverged.csv](../results/svm_sigmoid_all_nonconverged.csv)
- [svm_sigmoid_baseline.csv](../results/svm_sigmoid_baseline.csv)
- [svm_sigmoid_baseline_comparison.csv](../results/svm_sigmoid_baseline_comparison.csv)
- [svm_sigmoid_baseline_folds.csv](../results/svm_sigmoid_baseline_folds.csv)
- [svm_sigmoid_baseline_summary.csv](../results/svm_sigmoid_baseline_summary.csv)
- [svm_sigmoid_c_analysis.csv](../results/svm_sigmoid_c_analysis.csv)
- [svm_sigmoid_candidate_winners.csv](../results/svm_sigmoid_candidate_winners.csv)
- [svm_sigmoid_coef0_analysis.csv](../results/svm_sigmoid_coef0_analysis.csv)
- [svm_sigmoid_four_kernel_cv_comparison.csv](../results/svm_sigmoid_four_kernel_cv_comparison.csv)
- [svm_sigmoid_four_kernel_cv_winners.csv](../results/svm_sigmoid_four_kernel_cv_winners.csv)
- [svm_sigmoid_four_kernel_oof_comparison.csv](../results/svm_sigmoid_four_kernel_oof_comparison.csv)
- [svm_sigmoid_four_kernel_oof_winners.csv](../results/svm_sigmoid_four_kernel_oof_winners.csv)
- [svm_sigmoid_four_kernel_probability_ap.csv](../results/svm_sigmoid_four_kernel_probability_ap.csv)
- [svm_sigmoid_gamma_accuracy_pivot.csv](../results/svm_sigmoid_gamma_accuracy_pivot.csv)
- [svm_sigmoid_gamma_analysis.csv](../results/svm_sigmoid_gamma_analysis.csv)
- [svm_sigmoid_gamma_ap_pivot.csv](../results/svm_sigmoid_gamma_ap_pivot.csv)
- [svm_sigmoid_nonconverged.csv](../results/svm_sigmoid_nonconverged.csv)
- [svm_sigmoid_offset_ap_pivot.csv](../results/svm_sigmoid_offset_ap_pivot.csv)
- [svm_sigmoid_offset_gap_pivot.csv](../results/svm_sigmoid_offset_gap_pivot.csv)
- [svm_sigmoid_oof_metrics.csv](../results/svm_sigmoid_oof_metrics.csv)
- [svm_sigmoid_oof_predictions.csv](../results/svm_sigmoid_oof_predictions.csv)
- [svm_sigmoid_probability_folds.csv](../results/svm_sigmoid_probability_folds.csv)
- [svm_sigmoid_probability_metrics.csv](../results/svm_sigmoid_probability_metrics.csv)
- [svm_sigmoid_probability_screening_comparison.csv](../results/svm_sigmoid_probability_screening_comparison.csv)
- [svm_sigmoid_probability_summary.csv](../results/svm_sigmoid_probability_summary.csv)
- [svm_sigmoid_refinement_folds.csv](../results/svm_sigmoid_refinement_folds.csv)
- [svm_sigmoid_refinement_summary.csv](../results/svm_sigmoid_refinement_summary.csv)
- [svm_sigmoid_screening_folds.csv](../results/svm_sigmoid_screening_folds.csv)
- [svm_sigmoid_screening_summary.csv](../results/svm_sigmoid_screening_summary.csv)
- [svm_sigmoid_shortlisted.csv](../results/svm_sigmoid_shortlisted.csv)
- [svm_sigmoid_threshold_comparison.csv](../results/svm_sigmoid_threshold_comparison.csv)
- [svm_sigmoid_weight_comparison.csv](../results/svm_sigmoid_weight_comparison.csv)
- [svm_sigmoid_all_configurations.png](../results/figures/svm_sigmoid_all_configurations.png)
- [svm_sigmoid_class_weight_analysis.png](../results/figures/svm_sigmoid_class_weight_analysis.png)
- [svm_sigmoid_final_diagnostics.png](../results/figures/svm_sigmoid_final_diagnostics.png)
- [svm_sigmoid_four_kernel_comparison.png](../results/figures/svm_sigmoid_four_kernel_comparison.png)
- [svm_sigmoid_four_kernel_cv_metrics.png](../results/figures/svm_sigmoid_four_kernel_cv_metrics.png)
- [svm_sigmoid_four_kernel_probability_quality.png](../results/figures/svm_sigmoid_four_kernel_probability_quality.png)
- [svm_sigmoid_generalization_analysis.png](../results/figures/svm_sigmoid_generalization_analysis.png)
- [svm_sigmoid_hyperparameter_analysis.png](../results/figures/svm_sigmoid_hyperparameter_analysis.png)
- [svm_sigmoid_probability_comparison.png](../results/figures/svm_sigmoid_probability_comparison.png)
- [svm_sigmoid_screening_heatmaps.png](../results/figures/svm_sigmoid_screening_heatmaps.png)
- [svm_sigmoid_shortlisted_comparison.png](../results/figures/svm_sigmoid_shortlisted_comparison.png)

### Limitations

- The same cross-validation folds were used for hyperparameter tuning and model selection.
- Out-of-fold diagnostics are development-set estimates rather than independent test results.
- Candidate A remains the numerical AP winner.
- Candidate B was selected using a pragmatic secondary-metric trade-off rather than a formal statistical equivalence test.
- The sigmoid kernel is not positive semidefinite for all hyperparameter settings.
- Solver convergence does not establish a globally optimal solution for an indefinite kernel.
- Probability estimates exhibit imperfect calibration.
- Default SVC predictions and probability thresholding at 0.5 can disagree.
- Mean fold AP and pooled out-of-fold AP measure different aggregation procedures.
- Computational timings may depend on runtime resources and parallel execution settings.
- No statistical superiority over other SVM kernels has been established.
- The reserved test set remains unused for training, tuning and model selection.
- No PCA or resampling was performed.

---

## 5. Comprehensive SVM Kernel Comparison

### Experimental Protocol

- Dataset: Telco Customer Churn
- Total observations: 7043
- Training observations: 5634
- Reserved test observations: 1409
- Original input features: 19
- Encoded features: 46
- Stratified five-fold cross-validation
- Random state: 42
- Primary metric: Average Precision
- Numerical preprocessing: StandardScaler
- Categorical preprocessing: OneHotEncoder
- Balanced class weighting for selected SVM models
- No PCA
- No resampling
- Reserved test set not evaluated

### Selected Hyperparameters

| Kernel | C | gamma | degree | coef0 | Class Weight |
| --- | --- | --- | --- | --- | --- |
| Linear | 0.0100 | Not applicable | Not applicable | Not applicable | balanced |
| RBF | 10.0000 | 0.0010 | Not applicable | Not applicable | balanced |
| Polynomial | 0.5000 | 0.0100 | 3 | 0.5000 | balanced |
| Sigmoid | 1.0000 | 0.0100 | Not applicable | -0.7500 | balanced |


All four selected models use probability=True and
random_state=42.

### Baseline vs Selected Performance

| Kernel | Baseline AP | Selected AP | Absolute Improvement |
| --- | --- | --- | --- |
| Linear | 0.6167 | 0.6584 | 0.0417 |
| RBF | 0.6065 | 0.6595 | 0.0530 |
| Polynomial | 0.5921 | 0.6602 | 0.0681 |
| Sigmoid | 0.5299 | 0.6601 | 0.1302 |


### Mean Five-Fold Cross-Validation Results

| index | Linear SVM | RBF SVM | Polynomial SVM | Sigmoid SVM |
| --- | --- | --- | --- | --- |
| average_precision Mean | 0.6584 | 0.6595 | 0.6602 | 0.6601 |
| average_precision Std | 0.0170 | 0.0161 | 0.0168 | 0.0168 |
| roc_auc Mean | 0.8416 | 0.8424 | 0.8418 | 0.8420 |
| roc_auc Std | 0.0095 | 0.0099 | 0.0104 | 0.0100 |
| accuracy Mean | 0.7149 | 0.7055 | 0.7313 | 0.7254 |
| accuracy Std | 0.0077 | 0.0087 | 0.0097 | 0.0097 |
| precision Mean | 0.4787 | 0.4693 | 0.4962 | 0.4898 |
| precision Std | 0.0076 | 0.0085 | 0.0113 | 0.0108 |
| recall Mean | 0.8254 | 0.8334 | 0.8147 | 0.8181 |
| recall Std | 0.0228 | 0.0204 | 0.0311 | 0.0292 |
| f1 Mean | 0.6058 | 0.6003 | 0.6166 | 0.6125 |
| f1 Std | 0.0046 | 0.0071 | 0.0149 | 0.0124 |
| Train AP | 0.6598 | 0.6631 | 0.6651 | 0.6625 |
| AP Gap | 0.0014 | 0.0036 | 0.0049 | 0.0025 |
| Mean Fit Time (s) | 5.0506 | 7.0168 | 4.9034 | 7.7058 |


### Pooled Out-of-Fold Comparison

| index | Linear SVM | RBF SVM | Polynomial SVM | Sigmoid SVM |
| --- | --- | --- | --- | --- |
| PR-AUC (Decision Score) | 0.6533 | 0.6426 | 0.6576 | 0.6568 |
| PR-AUC (Probability) | 0.6505 | 0.6326 | 0.6561 | 0.6550 |
| ROC-AUC (Probability) | 0.8402 | 0.8372 | 0.8409 | 0.8410 |
| Accuracy | 0.7149 | 0.7055 | 0.7313 | 0.7254 |
| Precision | 0.4785 | 0.4691 | 0.4961 | 0.4896 |
| Recall | 0.8254 | 0.8334 | 0.8147 | 0.8181 |
| F1 | 0.6058 | 0.6003 | 0.6167 | 0.6126 |
| Brier Score | 0.1398 | 0.1462 | 0.1376 | 0.1380 |
| Log Loss | 0.4298 | 0.4448 | 0.4253 | 0.4256 |


### Probability AP Aggregation Comparison

| Model | Mean Fold Probability AP | Fold AP Std | Pooled OOF Probability AP | Difference (Mean - Pooled) |
| --- | --- | --- | --- | --- |
| Linear SVM | 0.658399 | 0.017069 | 0.650517 | 0.007882 |
| RBF SVM | 0.659066 | 0.016217 | 0.632576 | 0.026489 |
| Polynomial SVM | 0.660140 | 0.016849 | 0.656121 | 0.004019 |
| Sigmoid SVM | 0.659993 | 0.016776 | 0.654971 | 0.005022 |


### Numerical Metric Winners — Cross-Validation

| Metric | Preferred Direction | Numerical Winner | Value |
| --- | --- | --- | --- |
| average_precision Mean | max | Polynomial SVM | 0.6602 |
| average_precision Std | min | RBF SVM | 0.0161 |
| roc_auc Mean | max | RBF SVM | 0.8424 |
| accuracy Mean | max | Polynomial SVM | 0.7313 |
| precision Mean | max | Polynomial SVM | 0.4962 |
| recall Mean | max | RBF SVM | 0.8334 |
| f1 Mean | max | Polynomial SVM | 0.6166 |
| AP Gap | min | Linear SVM | 0.0014 |
| Mean Fit Time (s) | min | Polynomial SVM | 4.9034 |


### Numerical Metric Winners — Pooled OOF

| Metric | Preferred Direction | Numerical Winner | Value |
| --- | --- | --- | --- |
| PR-AUC (Decision Score) | max | Polynomial SVM | 0.6576 |
| PR-AUC (Probability) | max | Polynomial SVM | 0.6561 |
| ROC-AUC (Probability) | max | Sigmoid SVM | 0.8410 |
| Accuracy | max | Polynomial SVM | 0.7313 |
| Precision | max | Polynomial SVM | 0.4961 |
| Recall | max | RBF SVM | 0.8334 |
| F1 | max | Polynomial SVM | 0.6167 |
| Brier Score | min | Polynomial SVM | 0.1376 |
| Log Loss | min | Polynomial SVM | 0.4253 |


### Experimentation Summary

| Kernel | Baseline CV Fits | Tuning Configurations | Tuning CV Fits | Probability Candidates | Probability CV Fits | Total Outer CV Fits |
| --- | --- | --- | --- | --- | --- | --- |
| Linear | 5 | 18 | 90 | 3 | 15 | 110 |
| RBF | 5 | 28 | 140 | 4 | 20 | 165 |
| Polynomial | 5 | 37 | 185 | 5 | 25 | 215 |
| Sigmoid | 5 | 43 | 215 | 5 | 25 | 245 |


- Total hyperparameter tuning configurations: 126
- Total baseline outer CV fits: 20
- Total tuning outer CV fits: 630
- Total probability-enabled outer CV fits: 85
- Total outer CV fits: 735
- Final full-training refits: 4

These counts exclude internal probability estimation fits.



### Saved Model Verification

| Model | Model Size (Bytes) | Metadata Size (Bytes) | Checksum | Dataset Consistency | Training Split Consistency | CV Consistency |
| --- | --- | --- | --- | --- | --- | --- |
| svm_linear | 125250 | 10220 | PASSED | PASSED | PASSED | PASSED |
| svm_rbf | 123355 | 12031 | PASSED | PASSED | PASSED | PASSED |
| svm_poly | 128202 | 13783 | PASSED | PASSED | PASSED | PASSED |
| svm_sigmoid | 127072 | 15515 | PASSED | PASSED | PASSED | PASSED |


### Comparative Conclusions

- All four SVM kernels achieved competitive tuned AP.
- Selected mean CV AP values ranged from 0.6584 to 0.6602.
- Polynomial achieved the highest selected mean CV AP.
- Polynomial also achieved the highest selected CV accuracy,
  precision and F1.
- Polynomial led seven of the nine pooled OOF metrics.
- RBF achieved the highest mean CV ROC-AUC and recall.
- Linear achieved the smallest observed training-validation
  AP gap.
- Sigmoid achieved the highest pooled probability ROC-AUC.
- Balanced class weighting supported churn detection across
  all four kernels, at the cost of additional false positives.
- Nonlinear kernels offered only marginal ranking improvements
  over tuned Linear SVM in the investigated configurations.
- Polynomial is the provisional SVM recommendation based
  on development-set performance.
- All four fitted pipelines are retained for team integration.

### Methodological Limitations

- Cross-validation folds were reused during hyperparameter
  selection; the reported estimates may be optimistic.
- OOF results are development-set diagnostics, not independent
  test-set estimates.
- Small numerical differences do not establish statistical
  superiority.
- Average Precision is used as the project's PR-AUC metric;
  it is not trapezoidal integration of the PR curve.
- SVC class predictions and probability thresholding can
  disagree.
- Probability calibration is imperfect.
- Fit times depend on hardware and runtime conditions.
- Inference latency was not independently benchmarked.
- The project-wide final evaluation must use the agreed
  reserved test protocol after model configurations are frozen.
- The reserved test set remains unused in this notebook.

---

## 6. Multi-Layer Perceptron (MLP)

**Author:** Jeevana Srinivasan
**Implementation:** scikit-learn MLPClassifier
**Primary model:** `mlp_lbfgs`
**Secondary model:** `mlp_sgd`

### 6.1 Dataset and evaluation protocol

| Item | Value |
|---|---|
| Dataset | Telco-Customer-Churn.csv |
| Total observations | 7043 |
| Training observations | 5634 |
| Reserved test observations | 1409 |
| Train-test split | Stratified 80:20 |
| Random state | 42 |
| Official CV | Stratified five-fold, shuffled |
| Official CV random state | 42 |
| Primary metric | Average Precision (PR-AUC measure) |
| Original input features | 19 |
| Encoded features | 46 |
| Numerical preprocessing | StandardScaler |
| Categorical preprocessing | OneHotEncoder |
| PCA | Not performed |
| Resampling | Not performed |
| Class weighting | Not supported in this implementation |
| Reserved test evaluation | Not performed |

Preprocessing is fitted independently within each cross-validation training fold. Both final models include fitted preprocessing pipelines.

- Dataset SHA-256: `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a`
- Training order SHA-256: `9060d3bbb66e745579f58db91b13205e134e6c25f8eb866af8c61c08d8401115`
- Test order SHA-256: `aad552ce594bbb60508f760d867cb8ba0674861a958312d056654f49f5f3b8f0`
- MLP CV SHA-256: `e28ced4135cc9fea1a9f6328ee62c34b9b1062899db94a2c5777206d14c39140`

### 6.2 Hyperparameter experimentation

| Stage | Cumulative configurations | CV fits | Best AP |
|---|---:|---:|---:|
| Baseline | 1 | 5 | 0.646310 |
| Architecture and Duration | 22 | 110 | 0.654490 |
| Activation and Solver | 48 | 240 | 0.665121 |
| L2 Regularization | 78 | 390 | 0.665923 |
| Optimizer Tuning | 120 | 600 | 0.665923 |
| Early Stopping and Refinement | 154 | 770 | 0.668019 |

- Total hyperparameter configurations: 154
- Original hyperparameter search CV fits: 770
- Supplementary stability CV fits: 105
- Final OOF CV fits: 10
- Total MLP CV fits: 885
- Final full-training fits: 2

- Baseline AP: 0.646310
- Best AP: 0.668019
- Absolute AP improvement: 0.021709
- Relative AP improvement: 3.36%

Investigated hyperparameters:

- Single and double hidden-layer architectures
- Hidden-layer widths and trainable parameter counts
- ReLU, Tanh and Logistic activation functions
- Adam, SGD and L-BFGS solvers
- L2 regularization strength
- Initial learning rate
- Batch size
- SGD learning-rate schedule
- SGD momentum
- Training duration
- Internal early stopping
- Validation fraction and stopping patience
- Focused combinations of promising settings

### 6.3 Selected MLP configurations

| Parameter | MLP L-BFGS | MLP SGD |
|---|---|---|
| Role | Primary | Secondary |
| Architecture | 46 → 8 → 1 | 46 → 16 → 8 → 1 |
| Hidden activation | relu | tanh |
| Output activation | Sigmoid | Sigmoid |
| Solver | lbfgs | sgd |
| Alpha | 15.0 | 0.3 |
| Learning rate | Not applicable | 0.01 |
| Learning-rate schedule | Not applicable | constant |
| Batch size | Not applicable | auto |
| Momentum | Not applicable | 0.9 |
| Nesterov momentum | Not applicable | True |
| Maximum iterations | 500 | 100 |
| Early stopping | False | False |
| Tolerance | 0.0001 | 0.0001 |
| Trainable parameters | 385 | 897 |
| Random state | 42 | 42 |

Complete hyperparameter dictionaries are available in the corresponding model metadata JSON files.

### 6.4 Official five-fold CV results

These metrics use the project's original stratified five-fold CV with random state 42. They are the official MLP metrics for team-wide comparison.

| Metric | MLP L-BFGS Mean ± SD | MLP SGD Mean ± SD |
|---|---:|---:|
| PR-AUC | 0.668019 ± 0.014588 | 0.667362 ± 0.014386 |
| ROC-AUC | 0.848275 ± 0.011852 | 0.848025 ± 0.012461 |
| Accuracy | 0.807953 ± 0.010050 | 0.807776 ± 0.014405 |
| Precision | 0.677664 ± 0.028337 | 0.664225 ± 0.034797 |
| Recall | 0.528428 ± 0.025646 | 0.559197 ± 0.024613 |
| F1 | 0.593402 ± 0.021945 | 0.607005 ± 0.026979 |
| Brier Score | 0.134001 ± 0.004707 | 0.134321 ± 0.005671 |
| Log Loss | 0.413108 ± 0.011335 | 0.414214 ± 0.013589 |

| Diagnostic | MLP L-BFGS | MLP SGD |
|---|---:|---:|
| Training-validation AP gap | 0.016085 | 0.017902 |
| Mean fit time (s) | 0.821349 | 1.350597 |
| Mean iterations | 375.000000 | 100.000000 |
| Warning-free folds | 5.000000 | 0.000000 |
| Convergence warnings | 0.000000 | 5.000000 |

Standard deviations are population standard deviations across the five validation folds.

### 6.5 Supplementary stability evaluation

Seven frozen configurations were reevaluated using three alternative stratified CV partitions (seeds 7, 123 and 2026). Model random state remained 42 throughout. The original train-test split and official CV protocol were unchanged.

| Candidate | Official AP | Alternative AP | Combined AP | Alternative accuracy | Alternative recall | Alternative F1 | Warning-free folds |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 | 0.668019 | 0.662525 | 0.663899 | 0.805586 | 0.528205 | 0.590473 | 15/15 |
| M2 | 0.667362 | 0.662454 | 0.663681 | 0.808367 | 0.534671 | 0.596657 | 0/15 |
| M3 | 0.665139 | 0.661428 | 0.662356 | 0.809135 | 0.536232 | 0.598093 | 0/15 |
| M4 | 0.664023 | 0.658643 | 0.659988 | 0.806413 | 0.532219 | 0.593101 | 0/15 |
| M5 | 0.661978 | 0.660851 | 0.661133 | 0.804816 | 0.546488 | 0.597381 | 15/15 |
| M6 | 0.664016 | 0.662589 | 0.662946 | 0.805526 | 0.529766 | 0.591041 | 15/15 |
| M7 | 0.663122 | 0.660616 | 0.661243 | 0.802331 | 0.545596 | 0.593577 | 15/15 |

Alternative-partition results are supplementary robustness diagnostics, not official team metrics or independent test-set estimates.

### 6.6 Out-of-fold evaluation

Both frozen configurations were reevaluated using the official CV partition. All 16 original CV metric comparisons passed reproducibility checks.

| Metric | MLP L-BFGS | MLP SGD |
|---|---:|---:|
| AP | 0.665119 | 0.663314 |
| ROC-AUC | 0.847689 | 0.847241 |
| Accuracy | 0.807952 | 0.807774 |
| Precision | 0.676949 | 0.663492 |
| Recall | 0.528428 | 0.559197 |
| F1 | 0.593539 | 0.606897 |
| Brier Score | 0.134001 | 0.134322 |
| Log Loss | 0.413109 | 0.414216 |
| Specificity | 0.908915 | 0.897560 |

| Confusion matrix outcome | MLP L-BFGS | MLP SGD |
|---|---:|---:|
| True Negatives | 3762 | 3715 |
| False Positives | 377 | 424 |
| False Negatives | 705 | 659 |
| True Positives | 790 | 836 |

- OOF observations per model: 5634
- OOF coverage: 100%
- Classification agreement: 97.4973%
- Disagreeing predictions: 141
- Mean absolute probability difference: 0.021485
- Probability correlation: 0.993077

### 6.7 Final model training

Both selected configurations were fitted on the complete training partition of 5,634 observations.

| Metric | MLP L-BFGS | MLP SGD |
|---|---:|---:|
| Training PR-AUC | 0.687802 | 0.683467 |
| Training ROC-AUC | 0.858830 | 0.856486 |
| Training Accuracy | 0.813987 | 0.814519 |
| Training Precision | 0.687973 | 0.690678 |
| Training Recall | 0.547157 | 0.545151 |
| Training F1 | 0.609538 | 0.609346 |
| Training Brier Score | 0.129269 | 0.130280 |
| Training Log Loss | 0.400119 | 0.403063 |
| Fit time (s) | 2.787474 | 4.356679 |
| Actual iterations | 340.000000 | 100.000000 |
| Final objective loss | 0.411230 | 0.421251 |

**Note:** These are in-sample training results, not unseen-data performance estimates.

### 6.8 Final selection rationale

**mlp_lbfgs — Primary**

- Highest mean average precision in the original five-fold hyperparameter search.
- Highest original CV ROC-AUC and best Brier score and log loss among the evaluated configurations.
- Best worst-partition AP and smallest partition AP standard deviation across alternative CV seeds.
- No convergence warnings in original or alternative cross-validation folds.
- Compact single-hidden-layer architecture with 385 trainable parameters.
- Selected as the primary recommended MLP model.

**mlp_sgd — Secondary**

- Second-highest original CV average precision.
- Competitive AP across alternative CV partitions.
- Higher default-threshold recall and F1 than the primary L-BFGS model.
- Identifies 46 additional churners in pooled OOF predictions at the cost of 47 additional false alerts.
- Provides a complementary two-hidden-layer Tanh architecture trained using SGD.
- Selected despite iteration-limit warnings; the validated 100-iteration limit is retained.

SGD correctly identifies 46 additional churners in pooled OOF predictions, at the cost of 47 additional false-positive alerts. L-BFGS remains the primary model due to its ranking, probability quality, stability and compactness.

### 6.9 Limitations

- MLPClassifier in scikit-learn 1.6.1 does not support class_weight or fit-time sample_weight.
- Models were trained without class weighting or resampling.
- Repeated hyperparameter selection on the original CV folds may produce optimistic validation estimates.
- Alternative CV uses the same training observations and is supplementary robustness analysis, not an independent test estimate.
- Pooled OOF metrics are post-selection diagnostics.
- Default classification threshold was not tuned.
- Probability quality was assessed without a separate post-hoc calibration model.
- SGD reached the validated 100-iteration limit with convergence warnings in all original and alternative CV folds. The selected iteration limit is deliberately retained.
- Final full-training fit produced convergence warnings; see final_training for actual messages.

- Exact train-test membership across all teammates' notebooks has not been independently verified.
- The reserved test set must be evaluated only after the team freezes its model configurations.

### 6.10 Saved model artifacts

| Artifact | Size (bytes) |
|---|---:|
| `models/mlp_lbfgs.joblib` | 11561 |
| `models/mlp_lbfgs_metadata.json` | 19222 |
| `models/mlp_sgd.joblib` | 27494 |
| `models/mlp_sgd_metadata.json` | 19483 |

- `mlp_lbfgs.joblib` SHA-256: `c220a95c1fb990b5cef4c4e2450ebd8b57e9c66c7c219ec288afadde149e2cf2`
- `mlp_sgd.joblib` SHA-256: `6baa2c3feb08de0f3270ce2692efb5e94214a05f857d28590fd6ca5216a713fc`

Both fitted pipelines were successfully reloaded and tested on 100 training observations. Class predictions and probabilities were exactly identical before and after serialization. Maximum probability difference was zero.

### 6.11 Reproducibility environment

| Component | Version / Value |
|---|---|
| python | 3.13.18 |
| platform | Linux-6.6.159+-x86_64-with-glibc2.39 |
| cpu_count | 2 |
| scikit-learn | 1.6.1 |
| numpy | 2.4.6 |
| pandas | 2.2.3 |
| scipy | 1.16.3 |
| matplotlib | 3.10.0 |
| seaborn | 0.13.2 |
| joblib | 1.6.0 |

### 6.12 Supporting artifacts

- Notebook: `notebooks/03_mlp_jeevana.ipynb`
- Complete configuration results: `results/mlp_all_results.csv`
- Fold-level results: `results/mlp_all_folds.csv`
- Hyperparameters: `results/mlp_all_configurations.json`
- Stability analysis: `results/mlp_stability_new_fold_summary.csv`
- OOF metrics: `results/mlp_final_oof_metrics.csv`
- Final training: `results/mlp_final_training_summary.csv`
- Model registry: `results/mlp_model_registry.json`
- Model checksums: `results/mlp_model_artifact_manifest.csv`
- Experimental figures: `results/figures/mlp_*.png`

- Detailed experimentation log: https://docs.google.com/document/d/1vLqzCOpQVKo9W7I0Su89BtIP31FJbQAPs_g0HHWmV5M/edit

**Final status:**

- Hyperparameter experimentation completed.
- Both final MLP configurations frozen.
- Both pipelines trained and serialized.
- Serialization and checksum verification passed.
- Reserved test set not evaluated.
