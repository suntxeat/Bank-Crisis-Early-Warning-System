# Bank-Crisis-Early-Warning-System

### Early Detection of Bank Deterioration Using Integrated Indicators (Basel III + CAMELS)

A machine learning project that predicts the deterioration of a bank's financial health
**2 quarters (6 months) ahead**, giving regulators and management time to act preemptively.

> ⚠️ **Note:** This is an academic / portfolio project (coursework in "Machine Learning").
> The original FDIC dataset is not included in this repository due to size and licensing.
> See [Data](#-data) for how to reproduce the pipeline.

---

## Summary

Banking crises (e.g., the collapse of SVB in 2023) cause significant damage to the economy.
Early identification of a weakening bank allows regulators and management to take
preventive measures before failure.

This project builds a **binary classification model** that flags banks likely to enter
a crisis state within the next two quarters. The model aggregates:

- **Internal financial indicators** — Basel III & CAMELS ratios
- **Dynamic features** — lags, growth rates, volatility
- **Macroeconomic factors** — VIX, KBW Bank Index, Treasury yields, Fed Funds Rate
- **Structural characteristics** — bank size, charter type, region

The pipeline covers the full ML lifecycle: exploratory data analysis → feature engineering →
unsupervised dimensionality reduction (PCA) → class-imbalance handling → model training →
hyperparameter tuning → evaluation and interpretation.

---

## Objective

Develop a model for **early detection of deteriorating financial condition** of a bank
based on a multi-level system of integrated indicators, and identify the most
informative predictors of crisis.

**Practical value:** predict a crisis **~2 quarters ahead**, enabling timely regulatory
intervention.

---

## Data

| Source | Content | Period | Format |
|--------|---------|--------|--------|
| **FDIC** | Quarterly bank financial reports | 2012–2024 (52 quarters) | CSV (`;`-separated) |
| **Yahoo Finance** | VIX, KBW Index, Treasury yields | 2012–2024 | time series |
| **FRED** | Fed Funds Rate | 2012–2024 | time series |

- **~297,719 raw records**, **161 columns**
- Key identifiers: `CERT` (unique bank ID) and `REPDTE` (report date)
- Target is derived from a deterioration threshold on the integrated health index

> 🚫 **The raw FDIC data is not committed to this repo.** To reproduce, download quarterly
> FDIC call reports (2012–2024) and place the CSVs in the working directory. Macro series
> are pulled automatically via `yfinance` and `pandas_datareader`.

---

## Methodology

### 1. Exploratory Data Analysis (EDA)
- Dataset structure, dtypes, missing values
- Physical meaning of each financial feature
- Date range validation and quarter assignment
- Distribution analysis of key variables
- Outlier inspection (boxplots)
- Correlation matrix of financial indicators
- Time analysis: number of banks per year
- Normality check (Q-Q plots, e.g. for ROA)

### 2. Feature Engineering
- **Basel III & CAMELS ratios** (capital adequacy, asset quality, earnings, liquidity)
- **Winsorization** of outliers
- **Bank filtering** (minimum history / size)
- **Structural features** (size bucket, charter type, region)
- **Macro factors** (VIX, KBW, Treasury, Fed Funds)
- **Dynamic features** (lags, growth rates, volatility)

### 3. Unsupervised Learning (PCA)
- Built **integrated indices** via Principal Component Analysis
- Formed the **target variable** from a deterioration threshold on the integrated health index

### 4. Train / Test Split & Class Imbalance
- Time-aware split
- Class-imbalance handling (crisis events are rare)

### 5. Feature Selection
- `SelectFromModel` with a Random Forest to rank and keep the most informative features

### 6. Models Trained
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- SVM
- K-Nearest Neighbors

### 7. Tuning & Evaluation
- `GridSearchCV` for hyperparameter optimization
- Metrics: **Recall, Precision, F1, ROC-AUC, PR-AUC**
- Confusion matrix, feature importance, ROC & Precision-Recall curves
- **Learning curves** to diagnose bias/variance
- **Monitoring health zones** of a bank based on the integrated index `I₁₀₀`

---

## 📈 Results

> Fill in the exact numbers from the final section of the notebook (7.2 / 7.3 / 9.3).

| Model | Recall | Precision | F1 | ROC-AUC | PR-AUC |
|-------|--------|-----------|----|---------|--------|
| Logistic Regression | `[..]` | `[..]` | `[..]` | `[..]` | `[..]` |
| Random Forest | `[..]` | `[..]` | `[..]` | `[..]` | `[..]` |
| Gradient Boosting | `[..]` | `[..]` | `[..]` | `[..]` | `[..]` |
| XGBoost | `[..]` | `[..]` | `[..]` | `[..]` | `[..]` |
| **Best model** | **`[..]`** | **`[..]`** | **`[..]`** | **`[..]`** | **`[..]`** |

**Key findings:**
- `[Insert the top-3–5 most important features from the Feature Importance plot]`
- The integrated PCA-based health index proved `[more / comparably]` informative than raw ratios alone
- Recall was prioritized over precision, since **missing a failing bank is costlier than a false alarm**

---

## Tech Stack

**Language & Environment:** Python, Jupyter Notebook (Google Colab)
**Data:** `pandas`, `numpy`, `pandas_datareader`, `yfinance`
**ML:** `scikit-learn`, `xgboost`
**Visualization:** `matplotlib`, `seaborn`, `scipy.stats`


---

## How to Reproduce

```bash
git clone <repo-url>
cd bank-crisis-early-warning
pip install pandas numpy scikit-learn xgboost matplotlib seaborn scipy yfinance pandas_datareader
