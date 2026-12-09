# Logistic Regression, Naive Bayes, Linear and Polynomial Regression Results

## Evaluation Setup

- Dataset: IBM Telco Customer Churn
- Training samples: 5634
- Testing samples: 1409
- Cross-validation: 5-fold StratifiedKFold (shuffle=True)
- Random state: 42
- Primary metric: PR-AUC (Average Precision)
- Class imbalance: class_weight="balanced" for logistic regression, equal class priors for the Bayes models, balanced sample weights for linear and polynomial regression
- Accuracy, precision, recall and F1 use the 0.5 threshold. Linear and polynomial regression predict churn (0/1) as a number, and that prediction is used as the churn score.
- Feature engineering (FE): "No internet service" merged into "No"; gender and PhoneService dropped; added LogTenure = log(1 + tenure), LogTenure x month-to-month contract, and MonthlyCharges x fiber optic
- Standard deviation is across the 5 folds. "Baseline" means the same model with scikit-learn's default hyperparameters.

**Recommended model: Logistic Regression Elastic-Net with feature engineering** (section 5). CV PR-AUC 0.6738 +- 0.0155; test PR-AUC 0.6617.

## 1. Logistic Regression L1 (Lasso)

### Best Hyperparameters

- C: 0.1
- penalty: L1 (l1_ratio=1.0)
- solver: liblinear
- class_weight: balanced
- max_iter: 5000
- features: the 19 contract columns (3 numeric, scaled; 16 categorical, one-hot), no feature engineering

### Cross-Validation Results

| Metric | Mean | Standard Deviation |
|---|---|---|
| PR-AUC (Average Precision) | 0.6604 | 0.0152 |
| ROC-AUC | 0.8450 | 0.0119 |
| Accuracy | 0.7497 | 0.0145 |
| Precision | 0.5186 | 0.0179 |
| Recall | 0.7987 | 0.0324 |
| F1-score | 0.6287 | 0.0214 |

### Observations

- Tuned C = 0.1 gives a CV PR-AUC of 0.6604, against 0.6600 at the default C = 1. Regularisation strength barely matters for this model.
- No overfitting: train PR-AUC 0.6632 against validation 0.6604.
- Recall is high (79.87%) and precision lower (51.86%), because class_weight="balanced" pushes predictions towards churn.
- With feature engineering (LR_L1_FE, C = 0.3162) it rises to CV PR-AUC 0.6736 +- 0.0159, and test PR-AUC 0.6672, the highest test PR-AUC of all my models.
- Test set: PR-AUC 0.6363, ROC-AUC 0.8416, F1 0.6143.

### Saved Artifacts

- Model: models/logistic_regression_l1.joblib
- SHA256: 39fdd71b721cbe331ece0de34c4c235c92705da8891a5b2538277e5d884251eb
- Metadata: models/logistic_regression_l1_metadata.json

## 2. Logistic Regression L2 (Ridge)

### Best Hyperparameters

- C: 0.3162
- penalty: L2 (l1_ratio=0.0)
- solver: lbfgs
- class_weight: balanced
- max_iter: 5000
- features: the 19 contract columns (3 numeric, scaled; 16 categorical, one-hot), no feature engineering

### Cross-Validation Results

| Metric | Mean | Standard Deviation |
|---|---|---|
| PR-AUC (Average Precision) | 0.6601 | 0.0194 |
| ROC-AUC | 0.8458 | 0.0122 |
| Accuracy | 0.7487 | 0.0147 |
| Precision | 0.5171 | 0.0181 |
| Recall | 0.8013 | 0.0370 |
| F1-score | 0.6284 | 0.0224 |

### Observations

- Tuned C = 0.3162 gives a CV PR-AUC of 0.6601, the same as the default C = 1 to four decimals.
- No overfitting: train PR-AUC 0.6645 against validation 0.6601.
- Almost identical to L1 on every metric: the two penalties end up with nearly the same model.
- With feature engineering (LR_L2_FE, C = 100) it rises to CV PR-AUC 0.6736 +- 0.0157 and test PR-AUC 0.6601.
- Test set: PR-AUC 0.6341, ROC-AUC 0.8416, F1 0.6138.

### Saved Artifacts

- Model: models/logistic_regression_l2.joblib
- SHA256: d86dae9b15207ded629ee2e0541f27d73ec157148d54c2458be8de890c875a5a
- Metadata: models/logistic_regression_l2_metadata.json

## 3. Categorical Naive Bayes

### Best Hyperparameters

- alpha (smoothing): 0.5
- numeric columns: 10 quantile bins
- fit_prior: False (equal class priors)
- features: the 19 contract columns, categories kept as categories, no feature engineering

### Cross-Validation Results

| Metric | Mean | Standard Deviation |
|---|---|---|
| PR-AUC (Average Precision) | 0.6373 | 0.0164 |
| ROC-AUC | 0.8258 | 0.0110 |
| Accuracy | 0.7034 | 0.0098 |
| Precision | 0.4675 | 0.0097 |
| Recall | 0.8421 | 0.0184 |
| F1-score | 0.6011 | 0.0099 |

### Observations

- Tuned CV PR-AUC 0.6373, up from a baseline of 0.6326 (alpha = 1, 5 bins).
- Recall is very high (84.21%) but precision is low (46.75%).
- Its probabilities are over-confident: test log loss is 1.2001, against about 0.50 for logistic regression. A sigmoid-calibrated version on the FE columns brings log loss down to 0.4388, the best of all models.
- With feature engineering: CV PR-AUC 0.6534 (0.6543 calibrated).
- Test set: PR-AUC 0.6349, ROC-AUC 0.8198, F1 0.5907.

### Saved Artifacts

- Model: models/categorical_nb.joblib
- SHA256: 871d88e1c58e2728598c4b096117ace7668dfb1dfcca5650a50dc1ad79873dca
- Metadata: models/categorical_nb_metadata.json

## 4. Gaussian Naive Bayes

### Best Hyperparameters

- var_smoothing: 1.0 (picked from values up to 1; above 1 every probability collapses towards 0.5)
- priors: [0.5, 0.5]
- features: the 19 contract columns (3 numeric, scaled; 16 categorical, one-hot), no feature engineering

### Cross-Validation Results

| Metric | Mean | Standard Deviation |
|---|---|---|
| PR-AUC (Average Precision) | 0.6338 | 0.0140 |
| ROC-AUC | 0.8297 | 0.0102 |
| Accuracy | 0.6431 | 0.0062 |
| Precision | 0.4185 | 0.0040 |
| Recall | 0.8849 | 0.0143 |
| F1-score | 0.5682 | 0.0037 |

### Observations

- Tuning gives the biggest gain of the four Part 2 models: CV PR-AUC 0.6338 against 0.6086 at the default var_smoothing = 1e-9. The 0/1 one-hot columns break the normal-distribution assumption, and heavy smoothing compensates.
- Lowest PR-AUC of my models. Recall is very high (88.49%), but precision (41.85%) and accuracy (64.31%) are the lowest.
- Feature engineering helps it most of all models: CV PR-AUC rises to 0.6571 (+0.0233).
- Test set: PR-AUC 0.6107, ROC-AUC 0.8221, F1 0.5618.

### Saved Artifacts

- Model: models/gaussian_nb.joblib
- SHA256: bb8eb8b9e6eac89ef43e29dbcfe23ff8757965db35bddc5ac4001b8ae741738e
- Metadata: models/gaussian_nb_metadata.json

## 5. Logistic Regression Elastic-Net + Feature Engineering (recommended)

### Best Hyperparameters

- C: 10.0
- l1_ratio: 0.5 (half L1, half L2)
- solver: saga
- class_weight: balanced
- max_iter: 5000
- features: tenure, MonthlyCharges, TotalCharges, LogTenure, LogTenure_x_M2M, Monthly_x_Fiber + 14 cleaned categorical columns (feature engineering)

### Cross-Validation Results

| Metric | Mean | Standard Deviation |
|---|---|---|
| PR-AUC (Average Precision) | 0.6738 | 0.0155 |
| ROC-AUC | 0.8511 | 0.0124 |
| Accuracy | 0.7559 | 0.0130 |
| Precision | 0.5264 | 0.0164 |
| Recall | 0.7993 | 0.0304 |
| F1-score | 0.6347 | 0.0205 |

### Observations

- CV PR-AUC 0.6738, against 0.6732 with default settings (C = 1) and 0.6604 for the best logistic model without feature engineering. The gain comes from feature engineering, not from tuning.
- Best logistic regression model, and tied with the top models overall (Ridge FE 0.6739, LDA FE 0.6738). I recommend it because, unlike the regression models, it gives real probabilities (test log loss 0.4866).
- No overfitting: train PR-AUC 0.6791 against validation 0.6738.
- Against the team's tuned Gradient Boosting (CV PR-AUC 0.6713 +- 0.0183) it is 0.0025 higher, well within one standard deviation, so the two are effectively tied. Recall (79.93% vs 53.18%) and F1 (0.6347 vs 0.5935) are higher; accuracy (75.59% vs 80.69%) and precision (52.64% vs 67.22%) are lower, because balanced class weights make it predict churn more often. PR-AUC and ROC-AUC do not depend on the threshold, so they are the fair comparison.
- Test set: PR-AUC 0.6617, ROC-AUC 0.8474, F1 0.6233. With the threshold tuned for F1 on out-of-fold training predictions (0.586): accuracy 0.776, precision 0.562, recall 0.717, F1 0.630, MCC 0.480.

### Saved Artifacts

- Model: models/lr_elasticnet_fe.joblib
- SHA256: f8afda3a9871ab9275e2e2c39ad8ab28b3517eae4e935f03116cc16d00c4dcb1
- Metadata: models/lr_elasticnet_fe_metadata.json
- Loading needs src/lr_bayes_features.py importable (run from the repository root)

## 6. Linear Discriminant Analysis + Feature Engineering (best Bayes-family model)

### Best Hyperparameters

- solver: lsqr
- shrinkage: None (also the default; tuned over None, auto, 0.01, 0.1, 0.3)
- priors: [0.5, 0.5]
- features: tenure, MonthlyCharges, TotalCharges, LogTenure, LogTenure_x_M2M, Monthly_x_Fiber + 14 cleaned categorical columns (feature engineering)

### Cross-Validation Results

| Metric | Mean | Standard Deviation |
|---|---|---|
| PR-AUC (Average Precision) | 0.6738 | 0.0160 |
| ROC-AUC | 0.8511 | 0.0117 |
| Accuracy | 0.7519 | 0.0099 |
| Precision | 0.5213 | 0.0126 |
| Recall | 0.7980 | 0.0261 |
| F1-score | 0.6305 | 0.0149 |

### Observations

- CV PR-AUC 0.6738 +- 0.0160, the best of the Bayes family. Tuning kept the default, so tuned and baseline are the same.
- It beats every Naive Bayes model (best: Gaussian NB FE, 0.6571) because it models the correlations between features instead of assuming they are independent.
- With two classes, LDA ranks customers exactly like linear regression, so its CV metrics equal Linear Regression FE's. Only the probability-based metrics differ (test log loss 0.5067 vs 0.5021).
- Test set: PR-AUC 0.6580, ROC-AUC 0.8456, F1 0.6270.

### Saved Artifacts

- Model: models/lda_fe.joblib
- SHA256: cb20da29e72ada9f7807547cf276e24a1cc0f5b644edb9ee29ac05d9bdb2cdcc
- Metadata: models/lda_fe_metadata.json
- Loading needs src/lr_bayes_features.py importable (run from the repository root)

## 7. Linear Regression (OLS): without vs with Feature Engineering

### Best Hyperparameters

- no hyperparameters (ordinary least squares)
- target: churn as 0/1; the prediction is the churn score, cut at 0.5
- sample weights: balanced
- without FE: the 19 contract columns
- with FE: tenure, MonthlyCharges, TotalCharges, LogTenure, LogTenure_x_M2M, Monthly_x_Fiber + 14 cleaned categorical columns (feature engineering)

### Cross-Validation Results

| Metric | Without FE: Mean | Without FE: Std | With FE: Mean | With FE: Std |
|---|---|---|---|---|
| PR-AUC (Average Precision) | 0.6564 | 0.0179 | 0.6738 | 0.0160 |
| ROC-AUC | 0.8440 | 0.0111 | 0.8511 | 0.0117 |
| Accuracy | 0.7416 | 0.0126 | 0.7519 | 0.0099 |
| Precision | 0.5083 | 0.0152 | 0.5213 | 0.0126 |
| Recall | 0.8074 | 0.0329 | 0.7980 | 0.0261 |
| F1-score | 0.6237 | 0.0190 | 0.6305 | 0.0149 |

### Observations

- Feature engineering raises CV PR-AUC from 0.6564 to 0.6738 (+0.0174) and test PR-AUC from 0.6201 to 0.6580 (+0.0379).
- No overfitting in either version: train vs validation PR-AUC 0.6596 vs 0.6564 without FE, and 0.6782 vs 0.6738 with FE.
- Predictions can fall outside 0-1, so this model is only good for ranking customers, not for probabilities.
- Test set (with FE): PR-AUC 0.6580, ROC-AUC 0.8456, F1 0.6270.

### Saved Artifacts

- Not saved separately: it is a comparison model, and the best regression model (Ridge FE, section 8) is saved.

## 8. Ridge Regression + Feature Engineering (best regression model)

### Best Hyperparameters

- alpha: 0.3162
- sample weights: balanced
- features: tenure, MonthlyCharges, TotalCharges, LogTenure, LogTenure_x_M2M, Monthly_x_Fiber + 14 cleaned categorical columns (feature engineering)

### Cross-Validation Results

| Metric | Mean | Standard Deviation |
|---|---|---|
| PR-AUC (Average Precision) | 0.6739 | 0.0160 |
| ROC-AUC | 0.8512 | 0.0117 |
| Accuracy | 0.7526 | 0.0098 |
| Precision | 0.5223 | 0.0126 |
| Recall | 0.7973 | 0.0257 |
| F1-score | 0.6310 | 0.0145 |

### Observations

- Best regression model and the highest CV PR-AUC of all 23 models (0.6739 +- 0.0160), only 0.0001 above plain OLS. With 5,634 rows, OLS barely needs regularisation; the default alpha = 1 also gives 0.6738.
- Its CV ROC-AUC (0.8512) is the highest of all my models, and slightly above the team's Gradient Boosting (0.8504).
- No overfitting: train PR-AUC 0.6781 against validation 0.6739.
- Test set: PR-AUC 0.6589, ROC-AUC 0.8459, F1 0.6263, R-squared (balanced) 0.358.

### Saved Artifacts

- Model: models/ridge_fe.joblib
- SHA256: ef7109e9b420657e4f731b0be896c31fe6d82e2d0776b73ffc7fa049d7a8dab8
- Metadata: models/ridge_fe_metadata.json
- Loading needs src/lr_bayes_features.py importable (run from the repository root)

## 9. Polynomial Regression (degree 2, Ridge) + Feature Engineering

### Best Hyperparameters

- degree: 2 (all squares and pairwise interactions)
- StandardScaler after the expansion
- Ridge alpha: 10000
- sample weights: balanced
- features: tenure, MonthlyCharges, TotalCharges, LogTenure, LogTenure_x_M2M, Monthly_x_Fiber + 14 cleaned categorical columns (feature engineering)

### Cross-Validation Results

| Metric | Mean | Standard Deviation |
|---|---|---|
| PR-AUC (Average Precision) | 0.6721 | 0.0195 |
| ROC-AUC | 0.8497 | 0.0117 |
| Accuracy | 0.7584 | 0.0118 |
| Precision | 0.5300 | 0.0152 |
| Recall | 0.7946 | 0.0322 |
| F1-score | 0.6357 | 0.0185 |

### Observations

- Without regularisation (OLS) it overfits: train PR-AUC 0.7014 against validation 0.6366 +- 0.0306. Ridge with alpha = 10000 shrinks the gap to 0.016 (train 0.6881 vs validation 0.6721); the default alpha = 1 gives only 0.6389.
- Still slightly below the plain linear models (0.6738): the hundreds of extra squares and interactions add more noise than signal, and the two hand-made interactions already capture what matters.
- Feature engineering helps here too: CV PR-AUC 0.6608 without FE, 0.6721 with FE.
- Test set: PR-AUC 0.6583, ROC-AUC 0.8472, F1 0.6294.

### Saved Artifacts

- Not saved: comparison model.

## All 23 models together (sorted by CV PR-AUC)

| # | Model | FE | CV PR-AUC | CV ROC-AUC | CV F1 | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|---|---|---|---|
| 1 | Ridge regression | yes | 0.6739 +- 0.0160 | 0.8512 | 0.6310 | 0.6589 | 0.8459 |
| 2 | Elastic-Net regression | yes | 0.6739 +- 0.0159 | 0.8511 | 0.6308 | 0.6579 | 0.8457 |
| 3 | Linear regression (OLS) | yes | 0.6738 +- 0.0160 | 0.8511 | 0.6305 | 0.6580 | 0.8456 |
| 4 | LDA | yes | 0.6738 +- 0.0160 | 0.8511 | 0.6305 | 0.6580 | 0.8456 |
| 5 | Logistic regression Elastic-Net | yes | 0.6738 +- 0.0155 | 0.8511 | 0.6347 | 0.6617 | 0.8474 |
| 6 | Lasso regression | yes | 0.6737 +- 0.0159 | 0.8511 | 0.6308 | 0.6588 | 0.8458 |
| 7 | Logistic regression L2 | yes | 0.6736 +- 0.0157 | 0.8511 | 0.6333 | 0.6601 | 0.8470 |
| 8 | Logistic regression L1 | yes | 0.6736 +- 0.0159 | 0.8511 | 0.6340 | 0.6672 | 0.8495 |
| 9 | Polynomial regression (deg 2, Ridge) | yes | 0.6721 +- 0.0195 | 0.8497 | 0.6357 | 0.6583 | 0.8472 |
| 10 | Polynomial logistic regression (deg 2) | yes | 0.6720 +- 0.0176 | 0.8503 | 0.6378 | 0.6561 | 0.8470 |
| 11 | QDA | yes | 0.6689 +- 0.0177 | 0.8472 | 0.6172 | 0.6619 | 0.8442 |
| 12 | Polynomial regression (deg 2, Ridge) | no | 0.6608 +- 0.0181 | 0.8454 | 0.6229 | 0.6319 | 0.8396 |
| 13 | Logistic regression L1 | no | 0.6604 +- 0.0152 | 0.8450 | 0.6287 | 0.6363 | 0.8416 |
| 14 | Logistic regression L2 | no | 0.6601 +- 0.0194 | 0.8458 | 0.6284 | 0.6341 | 0.8416 |
| 15 | Gaussian NB | yes | 0.6571 +- 0.0151 | 0.8400 | 0.5864 | 0.6391 | 0.8353 |
| 16 | Linear regression (OLS) | no | 0.6564 +- 0.0179 | 0.8440 | 0.6237 | 0.6201 | 0.8356 |
| 17 | Categorical NB, calibrated | yes | 0.6543 +- 0.0186 | 0.8416 | 0.6200 | 0.6494 | 0.8392 |
| 18 | Categorical NB | yes | 0.6534 +- 0.0179 | 0.8413 | 0.6266 | 0.6490 | 0.8390 |
| 19 | Bernoulli NB | yes | 0.6449 +- 0.0174 | 0.8377 | 0.6230 | 0.6318 | 0.8319 |
| 20 | Categorical NB | no | 0.6373 +- 0.0164 | 0.8258 | 0.6011 | 0.6349 | 0.8198 |
| 21 | Polynomial regression (deg 2, OLS) | yes | 0.6366 +- 0.0306 | 0.8320 | 0.6207 | 0.6178 | 0.8315 |
| 22 | Polynomial regression (deg 2, OLS) | no | 0.6345 +- 0.0191 | 0.8349 | 0.6221 | 0.6014 | 0.8317 |
| 23 | Gaussian NB | no | 0.6338 +- 0.0140 | 0.8297 | 0.5682 | 0.6107 | 0.8221 |

The top eight models are within 0.0003 of each other, far less than the CV standard deviation (about 0.016), so they are statistically tied. Feature engineering improved every model.
