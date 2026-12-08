# Customer Churn Prediction and Retention Profiler

A machine learning project that predicts customer churn using the IBM Telco Customer Churn dataset. The project explores multiple classification algorithms and evaluates their ability to identify customers likely to leave a telecom service.

## 1. Dataset

- Dataset: IBM Telco Customer Churn
- Rows: 7,043
- Input features: 19
- Target: `Churn`
- Target classes: `Yes` (customer churned), `No` (customer retained)

Download the dataset into the project root:

```bash
wget https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv -O Telco-Customer-Churn.csv
```

## 2. Environment Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 3. Project Structure

```text
Customer-Churn-Telcomm/
├── data/                 # Additional local data
├── metrics/              # Model evaluation reports
├── models/               # Saved models and metric metadata
├── notebooks/            # EDA notebook
├── results/              # Experiment outputs
├── src/                  # Data preparation, training and experiments
├── .gitignore
├── README.md
├── requirements.txt
├── Telco-Customer-Churn.csv
└── 01_eda.md
```

## 4. Data Preparation

The shared data preparation pipeline is in `src/data_prep.py`.

The project uses:
- An 80:20 stratified train-test split.
- Random state 42 for reproducibility.
- Five-fold stratified cross-validation.
- The same shared split and preprocessing setup for model comparisons.

The test set is kept separate from cross-validation and model tuning.

## 5. Models Evaluated

The project explores the following classifiers:

- Logistic Regression
- Naive Bayes
- Random Forest
- Extra Trees
- Gradient Boosting
- XGBoost
- LightGBM
- CatBoost
- Support Vector Machine
- Multi-Layer Perceptron

Not every model's final results have been added to the team comparison yet.

## 6. Evaluation

The primary model-selection metric is Average Precision (PR-AUC), because the churn and non-churn classes are imbalanced.

Other evaluation metrics include:

- ROC-AUC
- Accuracy
- Precision
- Recall
- F1-score

Model comparisons use cross-validation results. The final model selection and independent test-set evaluation are pending completion of the team comparison.

## 7. Current Individual Model Results

The following are five-fold cross-validation results from individual experiments:

| Model | Average Precision (PR-AUC) | ROC-AUC |
|---|---:|---:|
| Gradient Boosting | 0.6713 ± 0.0183 | 0.8504 |
| XGBoost | 0.6707 ± 0.0208 | 0.8491 |
| LightGBM | 0.6705 ± 0.0196 | 0.8502 |
| CatBoost | 0.6698 ± 0.0228 | 0.8495 |
| Random Forest V3 | 0.6673 ± 0.0213 | 0.8481 |
| Random Forest V2 | 0.6652 ± 0.0209 | 0.8466 |
| ExtraTrees | 0.6567 ± 0.0164 | 0.8418 |

Gradient Boosting currently has the highest individual mean CV PR-AUC. The differences between the leading models are small, and their standard deviations overlap.

These are cross-validation results, not final test-set results. The final team-wide model selection is pending. PR-AUC is the primary comparison metric. The XGBoost and CatBoost configurations were selected using mean CV accuracy; the other five configurations were selected using mean CV PR-AUC.

Detailed results and hyperparameters are available in `metrics/model_comparison.md`.

## 8. Saved Model Artifacts

The following trained inference artifacts are saved in `models/`:

| Model | Inference artifact | Format |
|---|---|---|
| Random Forest V2 | `random_forest.joblib` | scikit-learn Pipeline |
| Random Forest V3 | `random_forest_v3.joblib` | scikit-learn Pipeline |
| ExtraTrees | `extratrees.joblib` | scikit-learn Pipeline |
| Gradient Boosting | `gradient_boosting.joblib` | scikit-learn Pipeline |
| XGBoost | `xgboost.joblib` | scikit-learn Pipeline |
| LightGBM | `lightgbm_pipeline.joblib` | Native-categorical inference wrapper |
| CatBoost | `catboost_pipeline.joblib` | Native-categorical inference wrapper |

The scikit-learn pipelines include their preprocessing steps. The LightGBM and CatBoost wrappers include the input preparation required by their native categorical models.

The LightGBM wrapper converts categorical columns to pandas `category` dtype. The CatBoost wrapper fills missing categorical values with `Missing` and converts them to strings. Both wrappers accept the cleaned Telco feature DataFrame and expose `predict()` and `predict_proba()`.

The original native model files (`lightgbm.joblib` and `catboost.cbm`) are also retained. The wrapper implementation is in `src/inference_pipeline.py`.

Model metadata and recorded CV metrics are stored in corresponding JSON files in `models/`. These CV metrics are not independent test-set results.

All saved models were fitted using the training split. The held-out test set remains reserved for final team-wide model selection and evaluation.

## 9. Reproducibility

- Use the shared data preparation pipeline in `src/data_prep.py`.
- Keep the random state and cross-validation setup consistent.
- Do not use the test set for tuning or model selection.
- Install the pinned dependencies from `requirements.txt`.

## 10. Project Status

Individual model development and experimentation are in progress. The final team-wide model comparison, model selection, and test-set evaluation will be updated after all team members' results are integrated.
