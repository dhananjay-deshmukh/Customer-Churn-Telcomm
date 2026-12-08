<!-- Text-only export of 01_eda.ipynb (plots removed). Give this file to an AI assistant. -->

# 01 – Exploratory Data Analysis: Telco Customer Churn

**Project:** AIT511 Project-II, Problem 3.1 – Customer Churn Prediction and Retention Profiler
**Team:** Dhananjay, Muskan, Lalitha, Jeevana · **Deadline:** 10 Dec 2026

## How to use this notebook (AI assistants must read this first)

This notebook is the **single reference for the dataset**. If you are an AI assistant helping a teammate:

1. Every finding is written out in Markdown **with its number**, so you do not need to see the plots.
2. The numbers come from running this notebook on the full 7,043-row file. If a re-run gives different numbers, the data file is a different version: check the row count.
3. **Section 10 (Shared modelling contract)** defines the cleaning, the train/test split, the CV scheme, the primary metric and the preprocessor that **every model must use**. Do not invent a different split or encoding: the scores must be comparable across teammates, and each model's inference preprocessing must follow its saved artifact requirements.
4. **Section 9 (Implications by teammate)** says what this data means for each model family.
5. A machine-readable summary is written to `results/eda_summary.json` at the end.

| Section | Content |
|---|---|
| 1 | Dataset card and data dictionary |
| 2 | Setup and loading |
| 3 | Data quality (types, missing values, duplicates, structure) |
| 4 | Cleaning |
| 5 | Target distribution and class imbalance |
| 6 | Numeric features |
| 7 | Categorical features |
| 8 | Interactions |
| 9 | Key findings and implications by teammate |
| 10 | Shared modelling contract (split, CV, metric, preprocessor) |
| 11 | Machine-readable summary |

## 1. Dataset card

| Item | Value |
|---|---|
| Name | IBM Telco Customer Churn |
| Source | Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn (file `WA_Fn-UseC_-Telco-Customer-Churn.csv`). Same data as IBM's sample: https://github.com/IBM/telco-customer-churn-on-icp4d |
| Rows | 7,043 (one row = one customer) |
| Columns | 21: 1 ID, 19 features, 1 target |
| Target | `Churn` – did the customer leave within the last month? Yes / No |
| Positive class | `Churn = Yes` (1,869 customers, 26.5%) |
| Structure | A single snapshot, **not a time series**: no dates, one row per customer. A stratified random split is valid. |
| Origin | A fictional telco created by IBM as a sample dataset. Results describe this dataset, not real-world customers in general (state this under Limitations). |

### Data dictionary

| Column | Group | Type | Values | Meaning |
|---|---|---|---|---|
| `customerID` | ID | string | unique | Identifier – **drop, never a feature** |
| `gender` | Demographic | binary | Male, Female | |
| `SeniorCitizen` | Demographic | binary | 0, 1 | Already numeric 0/1 – treat as categorical |
| `Partner` | Demographic | binary | Yes, No | Has a partner |
| `Dependents` | Demographic | binary | Yes, No | Has dependents |
| `tenure` | Account | integer | 0–72 | Months with the company |
| `Contract` | Account | 3 categories | Month-to-month, One year, Two year | |
| `PaperlessBilling` | Account | binary | Yes, No | |
| `PaymentMethod` | Account | 4 categories | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) | |
| `PhoneService` | Service | binary | Yes, No | |
| `MultipleLines` | Service | 3 categories | Yes, No, No phone service | |
| `InternetService` | Service | 3 categories | DSL, Fiber optic, No | |
| `OnlineSecurity` | Service | 3 categories | Yes, No, No internet service | |
| `OnlineBackup` | Service | 3 categories | Yes, No, No internet service | |
| `DeviceProtection` | Service | 3 categories | Yes, No, No internet service | |
| `TechSupport` | Service | 3 categories | Yes, No, No internet service | |
| `StreamingTV` | Service | 3 categories | Yes, No, No internet service | |
| `StreamingMovies` | Service | 3 categories | Yes, No, No internet service | |
| `MonthlyCharges` | Billing | float | 18.25–118.75 | Current monthly bill (USD) |
| `TotalCharges` | Billing | **string in the raw file** | 0–8,684.8 after cleaning | Total billed to date (USD); 11 blank values |
| `Churn` | **Target** | binary | Yes, No | |

**Feature groups used in code:** 3 numeric (`tenure`, `MonthlyCharges`, `TotalCharges`) and 16 categorical (everything else except `customerID` and `Churn`).

## 2. Setup and loading

Set `DATA_PATH` to where you saved the CSV. All randomness uses `RANDOM_STATE = 42`.

```python
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu

DATA_PATH = Path("Telco-Customer-Churn.csv")
RESULTS_DIR = Path("results")
RANDOM_STATE = 42

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 80            # keeps the saved notebook small enough to upload to an AI assistant
pd.set_option("display.max_columns", 30)
CHURN_COLORS = {"No": "#4C72B0", "Yes": "#DD8452"}

raw = pd.read_csv(DATA_PATH)
print("Shape:", raw.shape)
raw.head()
```

Output:
```
Shape: (7043, 21)
```

Output:
```
   customerID  gender  SeniorCitizen Partner Dependents  tenure PhoneService  \
0  7590-VHVEG  Female              0     Yes         No       1           No   
1  5575-GNVDE    Male              0      No         No      34          Yes   
2  3668-QPYBK    Male              0      No         No       2          Yes   
3  7795-CFOCW    Male              0      No         No      45           No   
4  9237-HQITU  Female              0      No         No       2          Yes   

      MultipleLines InternetService OnlineSecurity OnlineBackup  \
0  No phone service             DSL             No          Yes   
1                No             DSL            Yes           No   
2                No             DSL            Yes          Yes   
3  No phone service             DSL            Yes           No   
4                No     Fiber optic             No           No   

  DeviceProtection TechSupport StreamingTV StreamingMovies        Contract  \
0               No          No          No              No  Month-to-month   
1              Yes          No          No              No        One year   
2               No          No          No              No  Month-to-month   
3              Yes         Yes          No              No        One year   
4               No          No          No              No  Month-to-month   

  PaperlessBilling              PaymentMethod  MonthlyCharges TotalCharges  \
0              Yes           Electronic check           29.85        29.85   
1               No               Mailed check           56.95       1889.5   
2              Yes               Mailed check           53.85       108.15   
3               No  Bank transfer (automatic)           42.30      1840.75   
4              Yes           Electronic check           70.70       151.65   

  Churn  
0    No  
1    No  
2   Yes  
3    No  
4   Yes
```

## 3. Data quality

### 3.1 Column types

```python
raw.dtypes.astype(str).value_counts()
```

Output:
```
str        18
int64       2
float64     1
Name: count, dtype: int64
```

**Finding:** `TotalCharges` is read as **text**, not a number, even though it holds money amounts. The next cell shows why.

```python
blank_total = raw["TotalCharges"].astype(str).str.strip() == ""
print("Blank TotalCharges values:", blank_total.sum())
print("Tenure of those customers:", raw.loc[blank_total, "tenure"].unique())
print("Churn of those customers:", raw.loc[blank_total, "Churn"].value_counts().to_dict())
```

Output:
```
Blank TotalCharges values: 11
Tenure of those customers: [0]
Churn of those customers: {'No': 11}
```

**Finding:** 11 rows have a blank (space) `TotalCharges`. **All 11 have `tenure = 0`**: they are brand-new customers who have not been billed yet, and none of them churned.

**Decision:** convert `TotalCharges` to numeric and fill these 11 with **0**. The value is not unknown; it is genuinely zero. Dropping them would also be defensible (0.16% of rows), but filling keeps the app able to score brand-new customers.

### 3.2 Missing values and duplicates

```python
print("Missing values per column (raw):", int(raw.isna().sum().sum()))
print("Duplicate rows (including customerID):", raw.duplicated().sum())
print("Duplicate rows (ignoring customerID):", raw.drop(columns="customerID").duplicated().sum())
```

Output:
```
Missing values per column (raw): 0
Duplicate rows (including customerID): 0
Duplicate rows (ignoring customerID): 22
```

**Finding:** there are no `NaN` values apart from the 11 hidden blanks above. No customer appears twice. **22 rows are identical to another row on every feature** (different customers with the same profile, mostly short-tenure customers with few services).

**Decision:** keep them. They are different real customers, not data-entry duplicates, and removing them would change the true class balance.

### 3.3 Cardinality and hidden structure

```python
for col in raw.columns.drop(["customerID", "tenure", "MonthlyCharges", "TotalCharges"]):
    print(f"{col:18s} {raw[col].nunique()} values: {sorted(raw[col].astype(str).unique())}")
```

Output:
```
gender             2 values: ['Female', 'Male']
SeniorCitizen      2 values: ['0', '1']
Partner            2 values: ['No', 'Yes']
Dependents         2 values: ['No', 'Yes']
PhoneService       2 values: ['No', 'Yes']
MultipleLines      3 values: ['No', 'No phone service', 'Yes']
InternetService    3 values: ['DSL', 'Fiber optic', 'No']
OnlineSecurity     3 values: ['No', 'No internet service', 'Yes']
OnlineBackup       3 values: ['No', 'No internet service', 'Yes']
DeviceProtection   3 values: ['No', 'No internet service', 'Yes']
TechSupport        3 values: ['No', 'No internet service', 'Yes']
StreamingTV        3 values: ['No', 'No internet service', 'Yes']
StreamingMovies    3 values: ['No', 'No internet service', 'Yes']
Contract           3 values: ['Month-to-month', 'One year', 'Two year']
PaperlessBilling   2 values: ['No', 'Yes']
PaymentMethod      4 values: ['Bank transfer (automatic)', 'Credit card (automatic)', 'Electronic check', 'Mailed check']
Churn              2 values: ['No', 'Yes']
```

```python
internet_addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                   "TechSupport", "StreamingTV", "StreamingMovies"]
no_internet = raw["InternetService"] == "No"
print("Customers with InternetService = 'No':", no_internet.sum())
for col in internet_addons:
    same = ((raw[col] == "No internet service") == no_internet).all()
    print(f"  {col:17s} 'No internet service' exactly matches InternetService=='No': {same}")
same_phone = ((raw["MultipleLines"] == "No phone service") == (raw["PhoneService"] == "No")).all()
print("MultipleLines 'No phone service' exactly matches PhoneService=='No':", same_phone)
```

Output:
```
Customers with InternetService = 'No': 1526
  OnlineSecurity    'No internet service' exactly matches InternetService=='No': True
  OnlineBackup      'No internet service' exactly matches InternetService=='No': True
  DeviceProtection  'No internet service' exactly matches InternetService=='No': True
  TechSupport       'No internet service' exactly matches InternetService=='No': True
  StreamingTV       'No internet service' exactly matches InternetService=='No': True
  StreamingMovies   'No internet service' exactly matches InternetService=='No': True
MultipleLines 'No phone service' exactly matches PhoneService=='No': True
```

**Finding (important for linear models):** the category `"No internet service"` in the six add-on columns is **the same 1,526 customers** as `InternetService = "No"`. Likewise, `MultipleLines = "No phone service"` is exactly `PhoneService = "No"` (682 customers).

After one-hot encoding, this gives **7 identical dummy columns** (and 2 more for phone). That is perfect multicollinearity:
- **Logistic Regression:** coefficients for these columns are not individually meaningful; regularisation (L1/L2) handles it, but do not interpret them one by one.
- **LDA:** the covariance matrix becomes singular; use `solver="lsqr", shrinkage="auto"`, or the default `svd` solver.
- **Trees, SVC, MLP:** no problem.

## 4. Cleaning

This is the **same cleaning that goes into `src/data_prep.py`**. If you change it here, change it there too (and tell Dhananjay).

```python
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLS = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
TARGET = "Churn"


def clean_telco(df: pd.DataFrame) -> pd.DataFrame:
    # Return a cleaned copy of the raw Telco data.
    df = df.copy()
    df = df.drop(columns=["customerID"])                                   # identifier, not a feature
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)  # 11 blanks = tenure 0
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})      # treat as categorical like the others
    df[TARGET] = (df[TARGET] == "Yes").astype(int)                          # Yes = 1, No = 0
    return df


df = clean_telco(raw)
assert df.shape == (7043, 20)
assert df.isna().sum().sum() == 0
assert set(NUMERIC_COLS + CATEGORICAL_COLS + [TARGET]) == set(df.columns)
print("Clean shape:", df.shape)
df[NUMERIC_COLS].describe().round(2)
```

Output:
```
Clean shape: (7043, 20)
```

Output:
```
        tenure  MonthlyCharges  TotalCharges
count  7043.00         7043.00       7043.00
mean     32.37           64.76       2279.73
std      24.56           30.09       2266.79
min       0.00           18.25          0.00
25%       9.00           35.50        398.55
50%      29.00           70.35       1394.55
75%      55.00           89.85       3786.60
max      72.00          118.75       8684.80
```

**Result:** 7,043 rows × 20 columns (19 features + target), no missing values.

`SeniorCitizen` is mapped to "No"/"Yes" so that all 16 categorical columns go through the same one-hot encoder. This representation must also be preserved when preparing inference inputs.

## 5. Target distribution and class imbalance

```python
counts = df[TARGET].value_counts().sort_index()
rates = df[TARGET].value_counts(normalize=True).sort_index()
print(pd.DataFrame({"count": counts, "share": rates.round(4)}).rename(index={0: "No churn", 1: "Churn"}))

fig, ax = plt.subplots(figsize=(5, 3.5))
ax.bar(["No churn", "Churn"], counts.values, color=[CHURN_COLORS["No"], CHURN_COLORS["Yes"]])
for i, (c, r) in enumerate(zip(counts.values, rates.values)):
    ax.text(i, c + 60, f"{c:,} ({r:.1%})", ha="center")
ax.set_ylabel("Customers"); ax.set_title("Target: 26.5% of customers churned")
plt.tight_layout(); plt.show()
```

Output:
```
          count   share
Churn                  
No churn   5174  0.7346
Churn      1869  0.2654
```

**Finding:** 5,174 customers stayed (73.5%) and **1,869 churned (26.5%)**, a ratio of about 2.8 : 1.

**Implications (apply to every model):**
- A model that always predicts "No churn" scores **73.5% accuracy**. Accuracy is therefore a poor primary metric.
- **Primary metric: PR-AUC** (`average_precision`), which focuses on how well churners are ranked. Also report ROC-AUC, accuracy, precision, recall, F1 and the confusion matrix.
- Use a **stratified** split and stratified CV so every fold keeps the 26.5% rate.
- The imbalance is moderate, not extreme. `class_weight="balanced"` is enough; resampling (SMOTE) is not needed.

## 6. Numeric features

### 6.1 Distributions by churn

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, NUMERIC_COLS):
    for label, colour in [(0, CHURN_COLORS["No"]), (1, CHURN_COLORS["Yes"])]:
        sns.histplot(df.loc[df[TARGET] == label, col], ax=ax, stat="density", bins=30,
                     color=colour, alpha=0.5, label="Churn" if label else "No churn")
    ax.set_title(col); ax.legend()
plt.tight_layout(); plt.show()

summary = df.groupby(TARGET)[NUMERIC_COLS].median().rename(index={0: "No churn (median)", 1: "Churn (median)"})
summary.loc["skewness (all)"] = df[NUMERIC_COLS].skew()
for col in NUMERIC_COLS:
    p = mannwhitneyu(df.loc[df[TARGET] == 1, col], df.loc[df[TARGET] == 0, col]).pvalue
    summary.loc["Mann-Whitney p", col] = p
summary.round(3)
```

Output:
```
                   tenure  MonthlyCharges  TotalCharges
Churn                                                  
No churn (median)   38.00          64.425      1679.525
Churn (median)      10.00          79.650       703.550
skewness (all)       0.24          -0.221         0.963
Mann-Whitney p       0.00           0.000         0.000
```

**Findings:**

| Feature | Median (no churn) | Median (churn) | Reading |
|---|---|---|---|
| `tenure` | 38 months | **10 months** | Churners are much newer customers. The distribution is U-shaped: many customers at 1–6 months and many near 72. |
| `MonthlyCharges` | 64.4 | **79.7** | Churners pay more per month. Bimodal: a spike near 20 (no internet) and a broad hump at 70–100 (fibre). |
| `TotalCharges` | 1,679.5 | **703.6** | Churners have paid *less* in total, because they leave early. Right-skewed (skew 0.96). |

All three differences are highly significant (Mann–Whitney p < 0.001).

### 6.2 Outliers

```python
def iqr_outliers(s):
    q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1
    return int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())

print({col: iqr_outliers(df[col]) for col in NUMERIC_COLS})
fig, ax = plt.subplots(figsize=(10, 3))
sns.boxplot(data=(df[NUMERIC_COLS] - df[NUMERIC_COLS].mean()) / df[NUMERIC_COLS].std(), orient="h", ax=ax)
ax.set_title("Standardised numeric features: no points beyond 1.5×IQR"); plt.tight_layout(); plt.show()
```

Output:
```
{'tenure': 0, 'MonthlyCharges': 0, 'TotalCharges': 0}
```

**Finding:** **0 outliers** by the 1.5×IQR rule in all three numeric columns. All values lie in sensible business ranges (tenure 0–72 months, monthly bill 18–119).

**Decision:** no outlier removal or capping. `StandardScaler` is enough for the numeric columns. A log transform of `TotalCharges` is optional (skew 0.96); trees do not need it.

### 6.3 Correlations and the `TotalCharges` redundancy

```python
corr = df[NUMERIC_COLS + [TARGET]].corr()
fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
ax.set_title("Pearson correlation (Churn as 0/1)"); plt.tight_layout(); plt.show()

approx = df["tenure"] * df["MonthlyCharges"]
print("corr(TotalCharges, tenure × MonthlyCharges) =", round(np.corrcoef(df["TotalCharges"], approx)[0, 1], 4))
```

Output:
```
corr(TotalCharges, tenure × MonthlyCharges) = 0.9996
```

**Findings:**
- `TotalCharges` correlates 0.83 with `tenure` and 0.65 with `MonthlyCharges`.
- **`TotalCharges` ≈ `tenure` × `MonthlyCharges`** (correlation **0.9996**). It carries almost no information beyond the other two.
- Correlation with churn: `tenure` −0.35, `TotalCharges` −0.20, `MonthlyCharges` +0.19.

**Implications:**
- For **Logistic Regression / LDA**, the three numeric columns are strongly collinear, which makes their coefficients unstable. Regularisation handles this. An experiment worth logging: drop `TotalCharges` and compare CV scores (expect almost no change).
- For trees, the redundancy is harmless but splits importance between `tenure` and `TotalCharges`, so read importances with care.

### 6.4 Tenure bands

```python
tenure_band = pd.cut(df["tenure"], bins=[-1, 6, 12, 24, 48, 72],
                     labels=["0–6", "7–12", "13–24", "25–48", "49–72"])
band = df.groupby(tenure_band, observed=True)[TARGET].agg(churn_rate="mean", customers="size")
print(band.round(3))
ax = band["churn_rate"].plot(kind="bar", figsize=(6, 3.5), color=CHURN_COLORS["Yes"], rot=0)
ax.axhline(df[TARGET].mean(), ls="--", color="grey", label="overall 26.5%")
ax.set_ylabel("Churn rate"); ax.set_xlabel("Tenure (months)"); ax.legend()
ax.set_title("Churn falls steadily with tenure"); plt.tight_layout(); plt.show()
```

Output:
```
        churn_rate  customers
tenure                       
0–6          0.529       1481
7–12         0.359        705
13–24        0.287       1024
25–48        0.204       1594
49–72        0.095       2239
```

**Finding:** churn rate by tenure band: **0–6 months 52.9%** → 7–12: 35.9% → 13–24: 28.7% → 25–48: 20.4% → **49–72: 9.5%**. More than half of customers in their first six months leave. **The first months are the highest-risk period**, which is a key message for the retention profiles.

The relationship is monotonic but not linear (the steepest drop is in the first year). Tree models capture this automatically; for linear models, a tenure-band feature is an optional experiment.

## 7. Categorical features

### 7.1 Churn rate per category

```python
fig, axes = plt.subplots(4, 4, figsize=(18, 16))
overall = df[TARGET].mean()
for ax, col in zip(axes.ravel(), CATEGORICAL_COLS):
    rate = df.groupby(col)[TARGET].mean().sort_values(ascending=False)
    n = df[col].value_counts().reindex(rate.index)
    ax.bar(range(len(rate)), rate.values, color=CHURN_COLORS["Yes"])
    ax.set_xticks(range(len(rate)))
    ax.set_xticklabels([f"{str(k).replace(' (automatic)', '')}\n(n={v})" for k, v in n.items()], fontsize=8)
    ax.axhline(overall, ls="--", color="grey"); ax.set_ylim(0, 0.6); ax.set_title(col)
fig.suptitle("Churn rate by category (dashed line = overall 26.5%)", y=1.0)
plt.tight_layout(); plt.show()
```

### 7.2 Strength of association (Cramér's V)

```python
def cramers_v(x, y):
    table = pd.crosstab(x, y)
    chi2, p, _, _ = chi2_contingency(table)
    k = min(table.shape) - 1
    return np.sqrt(chi2 / (len(x) * k)), p

rows = []
for col in CATEGORICAL_COLS:
    v, p = cramers_v(df[col], df[TARGET])
    rates = df.groupby(col)[TARGET].mean()
    rows.append({"feature": col, "cramers_v": round(v, 3), "p_value": p,
                 "highest_churn_category": f"{rates.idxmax()} ({rates.max():.1%})",
                 "lowest_churn_category": f"{rates.idxmin()} ({rates.min():.1%})"})
assoc = pd.DataFrame(rows).sort_values("cramers_v", ascending=False).reset_index(drop=True)
assoc
```

Output:
```
             feature  cramers_v        p_value    highest_churn_category  \
0           Contract      0.410  5.863038e-258    Month-to-month (42.7%)   
1     OnlineSecurity      0.347  2.661150e-185                No (41.8%)   
2        TechSupport      0.343  1.443084e-180                No (41.6%)   
3    InternetService      0.322  9.571788e-160       Fiber optic (41.9%)   
4      PaymentMethod      0.303  3.682355e-140  Electronic check (45.3%)   
5       OnlineBackup      0.292  2.079759e-131                No (39.9%)   
6   DeviceProtection      0.282  5.505219e-122                No (39.1%)   
7        StreamingTV      0.231   5.528994e-82                No (33.5%)   
8    StreamingMovies      0.231   2.667757e-82                No (33.7%)   
9   PaperlessBilling      0.191   4.073355e-58               Yes (33.6%)   
10        Dependents      0.164   4.924922e-43                No (31.3%)   
11     SeniorCitizen      0.150   1.510067e-36               Yes (41.7%)   
12           Partner      0.150   2.139911e-36                No (33.0%)   
13     MultipleLines      0.040   3.464383e-03               Yes (28.6%)   
14      PhoneService      0.011   3.387825e-01               Yes (26.7%)   
15            gender      0.008   4.865787e-01            Female (26.9%)   

              lowest_churn_category  
0                   Two year (2.8%)  
1        No internet service (7.4%)  
2        No internet service (7.4%)  
3                         No (7.4%)  
4   Credit card (automatic) (15.2%)  
5        No internet service (7.4%)  
6        No internet service (7.4%)  
7        No internet service (7.4%)  
8        No internet service (7.4%)  
9                        No (16.3%)  
10                      Yes (15.5%)  
11                       No (23.6%)  
12                      Yes (19.7%)  
13         No phone service (24.9%)  
14                       No (24.9%)  
15                     Male (26.2%)
```

**Findings (ranked by Cramér's V; 0 = no association, 1 = perfect):**

| Rank | Feature | V | Highest churn | Lowest churn |
|---|---|---|---|---|
| 1 | `Contract` | **0.41** | Month-to-month 42.7% | Two year 2.8% |
| 2 | `OnlineSecurity` | 0.35 | No 41.8% | No internet 7.4% (Yes 14.6%) |
| 3 | `TechSupport` | 0.34 | No 41.6% | No internet 7.4% (Yes 15.2%) |
| 4 | `InternetService` | 0.32 | Fiber optic 41.9% | No internet 7.4% (DSL 19.0%) |
| 5 | `PaymentMethod` | 0.30 | Electronic check 45.3% | Credit card (auto) 15.2% |
| 6 | `OnlineBackup` | 0.29 | No 39.9% | No internet 7.4% |
| 7 | `DeviceProtection` | 0.28 | No 39.1% | No internet 7.4% |
| 8–9 | `StreamingTV`, `StreamingMovies` | 0.23 | No ~33.5% | No internet 7.4% |
| 10 | `PaperlessBilling` | 0.19 | Yes 33.6% | No 16.3% |
| 11 | `Dependents` | 0.16 | No 31.3% | Yes 15.5% |
| 12 | `SeniorCitizen` | 0.15 | Yes 41.7% | No 23.6% |
| 13 | `Partner` | 0.15 | No 33.0% | Yes 19.7% |
| 14 | `MultipleLines` | 0.04 | Yes 28.6% | No 25.0% |
| 15 | `PhoneService` | 0.01 | Yes 26.7% | No 24.9% |
| 16 | `gender` | **0.01** | Female 26.9% | Male 26.2% |

**Reading:**
- **Contract type is the strongest single signal.** Month-to-month customers churn 15× more often than two-year customers.
- **Missing "protective" add-ons** (online security, tech support) roughly triple the churn rate compared with having them.
- **Fibre customers churn twice as much as DSL customers**, even though fibre is the premium product. This suggests a price or service-quality problem (a hypothesis, not a proven cause).
- **Electronic check** payers churn about 3× more than automatic-payment customers.
- `gender`, `PhoneService` and `MultipleLines` carry almost no signal. Keep them in the pipeline (models can ignore them); dropping them is a feature-selection experiment worth logging.

## 8. Interactions

```python
ct = df.pivot_table(index="Contract", columns="InternetService", values=TARGET, aggfunc="mean")
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.heatmap(ct, annot=True, fmt=".1%", cmap="Oranges", ax=axes[0])
axes[0].set_title("Churn rate: Contract × InternetService")

sample = df.sample(3000, random_state=RANDOM_STATE)
sns.scatterplot(data=sample, x="tenure", y="MonthlyCharges", hue=TARGET, alpha=0.5, s=14, ax=axes[1],
                palette={0: CHURN_COLORS["No"], 1: CHURN_COLORS["Yes"]})
handles, _ = axes[1].get_legend_handles_labels()
axes[1].legend(handles, ["No churn", "Churn"], loc="lower right", framealpha=0.9)
axes[1].set_title("Churners: low tenure, high monthly charges (3,000-row sample)")
plt.tight_layout(); plt.show()
print(ct.round(3))
print("\nMedian MonthlyCharges by InternetService:\n", df.groupby("InternetService")["MonthlyCharges"].median())
```

Output:
```
InternetService    DSL  Fiber optic     No
Contract                                  
Month-to-month   0.322        0.546  0.189
One year         0.093        0.193  0.025
Two year         0.019        0.072  0.008

Median MonthlyCharges by InternetService:
 InternetService
DSL            56.150
Fiber optic    91.675
No             20.150
Name: MonthlyCharges, dtype: float64
```

```python
service_cols = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
n_services = (df[service_cols] == "Yes").sum(axis=1) + (df["InternetService"] != "No").astype(int)
df.groupby(n_services)[TARGET].agg(churn_rate="mean", customers="size").round(3)
```

Output:
```
   churn_rate  customers
1       0.109       1264
2       0.310        859
3       0.449        846
4       0.365        965
5       0.313        922
6       0.256        908
7       0.225        676
8       0.124        395
9       0.053        208
```

**Findings:**
- **Highest-risk segment: month-to-month + fibre → 54.6% churn.** Lowest: two-year + no internet → 0.8%.
- Within every contract type, fibre customers churn more than DSL. The effect of fibre is **not** only explained by contract.
- Fibre customers pay a median of **91.7/month** vs 56.2 for DSL and 20.2 for no internet. Much of the `MonthlyCharges` effect is really the internet type.
- In the scatter plot, churners concentrate at **tenure < 20 months and MonthlyCharges > 70**: the "new, expensive plan" profile.
- **Number of services** (0–9) has a hump shape: churn is low with 1 service (10.9%, mostly phone-only), peaks at **3 services (44.9%)** and falls to **5.3% with all 9**. Many services = an engaged, long-term customer.

These interactions are why tree models and the MLP may add a little over linear models. They are also the natural raw material for the **retention profiles** (Section 9).

## 9. Key findings and implications by teammate

### 9.1 Ten key findings

1. **7,043 customers, 19 features, target 26.5% churn.** Always predicting "No churn" gives 73.5% accuracy.
2. **Data quality is good:** only 11 blank `TotalCharges` (all tenure 0 → filled with 0), no other missing values, no outliers, 22 feature-identical rows kept.
3. **Contract** is the strongest predictor (month-to-month 42.7% vs two-year 2.8%).
4. **Tenure** is the strongest numeric predictor: 52.9% churn in the first 6 months vs 9.5% after 4 years.
5. **No online security / no tech support** roughly triples churn.
6. **Fiber optic** churns at 41.9% vs DSL 19.0%; fibre plans cost a median of 91.7/month.
7. **Electronic check** payers churn at 45.3% vs about 15–17% for automatic payment.
8. **`TotalCharges` ≈ `tenure` × `MonthlyCharges`** (r = 0.9996): redundant.
9. **"No internet service" duplicates `InternetService = No`** across 6 columns: perfect multicollinearity after one-hot encoding.
10. `gender`, `PhoneService` and `MultipleLines` carry almost no signal (Cramér's V ≤ 0.04).

**Expected results** (widely reported for this dataset): ROC-AUC about 0.80–0.85 for all good models, accuracy about 80%, PR-AUC about 0.62–0.67. Models will be close to each other; tuned Logistic Regression is usually as good as boosting. **A ROC-AUC above about 0.90 almost certainly means leakage**, so check the pipeline.

### 9.2 Implications by teammate

**Muskan – Logistic Regression (L1/L2), Naive Bayes, LDA**
- Expect Logistic Regression to be one of the best models: the signal is mostly additive in log-odds.
- Collinearity (finding 8 and 9) makes individual coefficients unstable. Use regularisation and interpret coefficients by **feature group**, not one dummy at a time.
- **LDA:** use `solver="lsqr", shrinkage="auto"` (or `svd`) because of the duplicate dummy columns.
- **Gaussian Naive Bayes** assumes independent, normally distributed features. Both are violated here (binary dummies, correlated charges), so expect lower ROC-AUC and poorly calibrated probabilities. Explain this in the report; it is a good viva point.
- Experiments worth logging: drop `TotalCharges`; drop `gender`/`PhoneService`/`MultipleLines`.

**Lalitha – Decision Tree, Random Forest, Gradient Boosting**
- Expected top splits: `Contract`, `tenure`, `InternetService`, `OnlineSecurity`/`TechSupport`, `PaymentMethod`.
- With only 7,043 rows, an unpruned tree overfits badly. Show train vs CV score for `max_depth=None` vs tuned.
- Impurity importance is shared between `tenure` and `TotalCharges` (redundant pair). Use **permutation importance** for the final ranking.

**Jeevana – SVC (linear, RBF) and MLP**
- Scaling matters for both: the shared preprocessor already applies `StandardScaler` to numeric columns.
- After one-hot encoding there are about **46 columns**; the data is small, so SVC trains quickly. Set `probability=True` on the saved model so the app can show a probability.
- For the MLP, keep it small (1–2 hidden layers, 16–32 units) with `early_stopping=True`. With 5,634 training rows, larger nets just overfit.
- **PCA experiment:** the one-hot columns are many and redundant, so PCA (95% variance) may shrink the input without losing much signal. Report whether it helps SVC.

**Dhananjay – Retention profiler (K-Means / GMM) and project integration**
- Natural profiles visible in this EDA: (a) **new month-to-month fibre customers on high bills**, (b) **customers with no protective add-ons paying by electronic check**, (c) **low-engagement customers with few services**. Clustering should confirm or refine these.
- K-Means on one-hot data uses Euclidean distance, which treats all dummies equally. Cluster on the scaled numeric columns plus a few key binary flags, or on PCA components, and justify the choice.
- The app form needs **19 inputs**, with categories exactly as listed in the data dictionary (`SeniorCitizen` as "No"/"Yes").

## 10. Shared modelling contract

**Every teammate must use the same train/test split, cross-validation strategy, and evaluation metrics.** The shared definitions are in `src/data_prep.py`; import them rather than creating separate splits or preprocessing logic.

| Item | Value |
|---|---|
| Test set | 20% stratified hold-out, `random_state=42` → **5,634 train / 1,409 test**. Keep the test set untouched until final model selection is complete. |
| Model selection | 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on the training set only |
| Primary metric | PR-AUC (`average_precision`). Also report ROC-AUC, accuracy, precision, recall, and F1. |
| Standard preprocessing | For sklearn pipeline models: `StandardScaler` on 3 numeric columns and `OneHotEncoder(handle_unknown="ignore")` on 16 categorical columns, fitted inside the pipeline. |
| Native categorical models | CatBoost and LightGBM may use their native categorical handling. Their input preparation and saved artifact formats are model-specific and must be documented with the model. |
| Imbalance | Use `class_weight="balanced"` or an equivalent supported weighting strategy where appropriate; document any resampling or weighting experiments. |
| Saving | Save the complete inference artifact and metadata. Sklearn pipelines may use `joblib`; CatBoost may use its native `.cbm` format. Document required input columns and preprocessing for every artifact. |

The shared split, CV, and scoring definitions remain the same even when a model uses a different preprocessing strategy. Do not fit preprocessing on the held-out test set.

```python
import sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

X = df.drop(columns=[TARGET])
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
PRIMARY_METRIC = "average_precision"          # PR-AUC
SCORING = ["average_precision", "roc_auc", "accuracy", "precision", "recall", "f1"]


def build_preprocessor() -> ColumnTransformer:
    # Unfitted preprocessor: fit it only inside a Pipeline on training data.
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
    ])


print(f"Train: {X_train.shape}, churn rate {y_train.mean():.4f}")
print(f"Test:  {X_test.shape}, churn rate {y_test.mean():.4f}")

# Fitted here ONLY to report the encoded width; models must fit it inside their own Pipeline.
n_encoded = build_preprocessor().fit(X_train).transform(X_train.head()).shape[1]
print("Columns after encoding:", n_encoded)
print("scikit-learn version used:", sklearn.__version__)
```

Output:
```
Train: (5634, 19), churn rate 0.2654
Test:  (1409, 19), churn rate 0.2654
Columns after encoding: 46
scikit-learn version used: 1.9.1
```

**Result:** 5,634 training rows and 1,409 test rows, both with a 26.5% churn rate. After encoding there are **46 columns** (3 scaled numeric + 43 one-hot).

**Example – how a teammate uses the contract:**

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_validate

pipe = Pipeline([("prep", build_preprocessor()),
                 ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))])
scores = cross_validate(pipe, X_train, y_train, cv=CV, scoring=SCORING)
print(scores["test_average_precision"].mean())
```

## 11. Machine-readable summary

Written to `results/eda_summary.json` for reproducibility and reference (including dataset and category information).

```python
eda_summary = {
    "dataset": "IBM Telco Customer Churn",
    "source": "https://www.kaggle.com/datasets/blastchar/telco-customer-churn",
    "rows": int(len(df)), "n_features": len(NUMERIC_COLS) + len(CATEGORICAL_COLS),
    "target": TARGET, "positive_class": "Churn = Yes (encoded 1)",
    "churn_rate": round(float(y.mean()), 4),
    "majority_baseline_accuracy": round(float(1 - y.mean()), 4),
    "numeric_cols": NUMERIC_COLS, "categorical_cols": CATEGORICAL_COLS,
    "category_values": {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL_COLS},
    "numeric_ranges": {c: [float(df[c].min()), float(df[c].max())] for c in NUMERIC_COLS},
    "cleaning": ["drop customerID",
                 "TotalCharges -> numeric, 11 blanks (all tenure 0) filled with 0",
                 "SeniorCitizen 0/1 -> 'No'/'Yes'",
                 "Churn Yes/No -> 1/0",
                 "22 feature-identical rows kept; no outliers removed"],
    "split": {"test_size": 0.2, "stratify": True, "random_state": RANDOM_STATE,
              "train_rows": int(len(X_train)), "test_rows": int(len(X_test))},
    "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
    "primary_metric": PRIMARY_METRIC,
    "encoded_columns": int(n_encoded),
    "top_associations_cramers_v": assoc.set_index("feature")["cramers_v"].head(8).to_dict(),
    "churn_rate_by_tenure_band": band["churn_rate"].round(3).astype(float).to_dict(),
    "known_redundancies": ["TotalCharges ~= tenure * MonthlyCharges (r=0.9996)",
                           "'No internet service' in 6 add-on columns == InternetService 'No'",
                           "MultipleLines 'No phone service' == PhoneService 'No'"],
    "leakage_warning": "ROC-AUC above ~0.90 on this dataset almost certainly indicates leakage",
    "sklearn_version": sklearn.__version__,
}
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
with open(RESULTS_DIR / "eda_summary.json", "w") as f:
    json.dump(eda_summary, f, indent=2)
print(json.dumps(eda_summary, indent=2)[:1500], "...")
```

Output:
```
{
  "dataset": "IBM Telco Customer Churn",
  "source": "https://www.kaggle.com/datasets/blastchar/telco-customer-churn",
  "rows": 7043,
  "n_features": 19,
  "target": "Churn",
  "positive_class": "Churn = Yes (encoded 1)",
  "churn_rate": 0.2654,
  "majority_baseline_accuracy": 0.7346,
  "numeric_cols": [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
  ],
  "categorical_cols": [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
  ],
  "category_values": {
    "gender": [
      "Female",
      "Male"
    ],
    "SeniorCitizen": [
      "No",
      "Yes"
    ],
    "Partner": [
      "No",
      "Yes"
    ],
    "Dependents": [
      "No",
      "Yes"
    ],
    "PhoneService": [
      "No",
      "Yes"
    ],
    "MultipleLines": [
      "No",
      "No phone service",
      "Yes"
    ],
    "InternetService": [
      "DSL",
      "Fiber optic",
      "No"
    ],
    "OnlineSecurity": [
      "No",
      "No internet service",
      "Yes"
    ],
    "OnlineBackup": [
      "No",
      "No internet service",
      "Yes"
    ],
    "DeviceProtection": [
      "No",
      "No internet service",
      "Yes"
    ],
    "TechSupport": [
      "No",
      "No internet service",
      "Yes"
    ],
    "Streami ...
```
