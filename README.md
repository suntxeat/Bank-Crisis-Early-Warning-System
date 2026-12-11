# Bank-Crisis-Early-Warning-System

### Early Detection of Bank Deterioration Using Integrated Indicators (Basel III + CAMELS)

A machine learning project that predicts the deterioration of a bank's financial health **2 quarters (6 months) ahead**, giving regulators and management time to act preemptively.

> **Note:** This is an academic / portfolio project (coursework in Machine Learning).
> The original FDIC dataset is not included in this repository due to size and licensing.
> See [Data](#data) for how to reproduce the pipeline.

---

## Summary

Banking crises (e.g., the collapse of SVB in 2023) can cause significant damage to the economy. Early identification of a weakening bank allows regulators and management to take preventive measures before failure.

This project builds a **binary classification model** that flags banks likely to enter a crisis state within the next two quarters. The model aggregates:

- **Internal financial indicators** — Basel III and CAMELS ratios
- **Dynamic features** — lags, growth rates, acceleration, moving averages and volatility
- **Macroeconomic factors** — VIX, KBW Bank Index, Treasury yields and the Federal Funds Rate
- **Structural characteristics** — bank size, charter type and region

The pipeline covers the ML lifecycle: exploratory data analysis → feature engineering → PCA-based integrated indicators → class-imbalance handling → model training → hyperparameter tuning → evaluation and interpretation.

---

## Objective

Develop a model for **early detection of deteriorating financial condition** of a bank based on a multi-level system of integrated indicators, and identify the most informative predictors of crisis.

**Practical value:** predict a crisis approximately **2 quarters (6 months) ahead**, enabling timely regulatory intervention.

---

## Data

| Source | Content | Period | Format |
|--------|---------|--------|--------|
| **FDIC** | Quarterly bank financial reports | 2012–2024 (52 quarters) | CSV (`;`-separated) |
| **Yahoo Finance** | VIX, KBW Bank Index, Treasury yields | 2012–2024 | Time series |
| **FRED** | Federal Funds Rate | 2012–2024 | Time series |

Dataset details reported in the notebook:

- **297,719 raw records**
- **161 original columns**
- **279,285 records** after bank-history filtering
- **6,637 banks** after filtering
- Key identifiers: `CERT` (bank ID) and `REPDTE` (report date)

The target is derived from a deterioration event and shifted by two quarters: `target(t) = Event(t+2)`.

> **The raw FDIC data is not committed to this repository.** To reproduce the project, download the quarterly FDIC call-report CSV files for 2012–2024 and place them in the working directory. Macro series are retrieved in the notebook using `yfinance` and `pandas_datareader`.

---

## Methodology

### 1. Exploratory Data Analysis (EDA)

- Dataset structure, data types and missing values
- Physical meaning of financial features
- Date-range validation and quarter assignment
- Distribution analysis of key variables
- Outlier inspection using boxplots
- Correlation matrix of financial indicators
- Number of banks by year
- Normality check using Q-Q plots (e.g. ROA)

**EDA findings:**

- The raw dataset contains 297,719 rows across 52 quarters.
- The filtered dataset contains 6,637 banks.
- `CET1_RATIO` has the highest missing-value share (approximately 15%); other examined features have less than 5%.
- Assets, equity and deposits are strongly right-skewed; ROA is described in the notebook as approximately normally distributed.
- The number of banks declines over time, consistent with consolidation in the banking sector.
- The original crisis class is highly imbalanced (approximately 0.55%).

### 2. Feature Engineering

- **Basel III and CAMELS ratios:** capital adequacy, leverage, liquidity, asset quality and profitability
- **Winsorization:** clipping outliers at the 1st and 99th percentiles
- **Bank filtering:** retaining banks with at least 12 quarterly observations
- **Structural features:** size bucket, region and charter type
- **Macroeconomic factors:** VIX, Treasury yields, KBW Bank Index and Federal Funds Rate
- **Dynamic features:** lags (1–4 quarters), changes, growth rates, acceleration, 4-quarter moving averages and volatility

### 3. Unsupervised Learning (PCA)

Principal Component Analysis is used to construct integrated indicators:

- `I_bank_t` — integrated bank financial-health indicator
- `I_dyn_t` — integrated dynamic indicator
- `I_macro_t` — integrated macroeconomic indicator

The crisis event is defined using four binary conditions:

1. CAR < 8%
2. ROA < 0%
3. NPL > 8%
4. A sharp decline in `I_bank` (below −1 standard deviation)

An event is registered when **at least two of the four conditions** are met. The prediction target is shifted two quarters forward.

### 4. Train / Test Split and Class Imbalance

A time-based split is used:

- **Train:** 2012–2018
- **Test:** 2019–2024

The notebook reports an original crisis share of approximately 0.55%. To reduce the training imbalance, undersampling is applied **only to the training set**:

- 1,028 crisis observations
- 5,000 randomly sampled normal observations
- **6,028 training observations after balancing**

The test set is not undersampled:

- **107,167 test observations**
- Approximately 0.47% crisis observations

Class weighting / `scale_pos_weight` is also used where supported.

### 5. Feature Selection

`SelectFromModel` with a Random Forest is used to rank raw financial and dynamic features. The notebook reports selecting the **top 20 raw features**.

### 6. Final Feature Set

The notebook describes a final set of **26 features**:

- 3 integrated indicators: `I_bank_t`, `I_dyn_t`, `I_macro_t`
- 20 selected raw features
- 3 encoded structural features: `size_bucket_encoded`, `region_encoded`, `charter_type_encoded`

`StandardScaler` is fitted on the training data.

### 7. Models Trained

Seven classification algorithms are compared:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting
5. XGBoost
6. Support Vector Machine (SVM)
7. k-Nearest Neighbors (k-NN)

### 8. Hyperparameter Tuning and Evaluation

- `GridSearchCV` with `TimeSeriesSplit` (3 folds)
- Optimization metric: Recall
- Metrics reported: Recall, ROC-AUC and PR-AUC
- Confusion matrix, feature importance, ROC curve and Precision–Recall curve
- Learning curves
- Monitoring zones based on the integrated `I₁₀₀` health index

---

## Results

### Model comparison before tuning

The following values are copied from the notebook's model-comparison output. Precision and F1 were **not recorded** in that experiment.

| Model | Recall | Precision | F1 | ROC-AUC | PR-AUC |
|-------|--------|-----------|----|---------|--------|
| Logistic Regression | 0.8337 | N/A | N/A | 0.8619 | 0.0717 |
| Random Forest | 0.6337 | N/A | N/A | 0.9354 | 0.1134 |
| Gradient Boosting | 0.7149 | N/A | N/A | 0.9444 | 0.1213 |
| XGBoost (before tuning) | 0.7782 | N/A | N/A | 0.9294 | 0.1114 |
| **Best tuned model: XGBoost** | **0.9109** | **N/A** | **N/A** | **0.9091** | **0.1241** |

The notebook also evaluated Decision Tree, SVM and k-NN:

| Model | Recall | ROC-AUC | PR-AUC |
|-------|--------|---------|--------|
| Decision Tree | 0.6337 | 0.7584 | 0.0176 |
| SVM | 0.7307 | 0.9017 | 0.0843 |
| k-NN | 0.5069 | 0.8325 | 0.0690 |

### Tuned XGBoost

**Best hyperparameters:**

- `learning_rate = 0.01`
- `max_depth = 3`
- `n_estimators = 100`

**Reported test metrics:**

- **Recall: 0.9109**
- **ROC-AUC: 0.9091**
- **PR-AUC: 0.1241**

The notebook reports the following confusion-matrix counts:

- True Positives (TP): 628
- False Positives (FP): 7,466
- False Negatives (FN): 69

**Metric consistency note:** the reported confusion-matrix counts imply a Recall of `628 / (628 + 69) = 0.9010`, whereas the model-evaluation output reports Recall = `0.9109`. These figures do not reconcile in the saved notebook. Precision and F1 are therefore left as N/A rather than being inferred from inconsistent results. Re-running the final evaluation cell and confusion-matrix cell on the same `y_test` and `y_pred_best` is necessary to obtain a consistent set of counts and metrics.

### Key findings

The notebook's XGBoost feature-importance discussion identifies the following top five features:

1. `I_bank_t` — integrated bank-health indicator
2. `ROA` — return on assets
3. `ROE` — return on equity
4. `ROA_lag1` — one-quarter lag of ROA
5. `ROE_lag1` — one-quarter lag of ROE

The results suggest that the integrated bank-health indicator and profitability measures are informative predictors. In the initial model comparison, Logistic Regression achieved the highest Recall, while Gradient Boosting had the highest ROC-AUC and PR-AUC. After hyperparameter tuning, XGBoost achieved a higher reported Recall and PR-AUC than in its initial comparison run.

Recall is particularly important in this application because failing to flag a deteriorating bank may be more costly than generating a false alarm. However, the large number of false positives means that the model should be treated as an early-warning screening tool, not as an autonomous regulatory decision system.

### Bank-health monitoring zones

The notebook maps `I_bank_t` to a 0–100 scale:

`I₁₀₀ = (I_bank_t − I_min) / (I_max − I_min) × 100`

| Zone | I₁₀₀ | Interpretation | Suggested action |
|------|-------|----------------|------------------|
| Red | < 30 | Critical risk | Immediate review and capital assessment |
| Yellow | 30–60 | Watch zone | Enhanced monitoring and trend analysis |
| Green | > 60 | Stable condition | Routine monitoring |

Reported distribution on the balanced training sample:

- **Green (Stable):** 1,634 observations
- **Yellow (Watch):** 4,104 observations
- **Red (Critical):** 290 observations

---

## Tech Stack

**Language & Environment:** Python, Jupyter Notebook, Google Colab

**Data:** `pandas`, `numpy`, `pandas_datareader`, `yfinance`

**Machine Learning:** `scikit-learn`, `xgboost`

**Visualization & Statistics:** `matplotlib`, `seaborn`, `scipy`

---

## How to Reproduce

1. Clone the repository.
2. Download the required quarterly FDIC call-report CSV files for 2012–2024.
3. Place the CSV files in the directory expected by the notebook (`/content/*.csv` in Google Colab).
4. Open the notebook in Google Colab or Jupyter.
5. Install the dependencies.
6. Run the notebook cells in order.

```bash
git clone <repo-url>
cd bank-crisis-early-warning

pip install pandas numpy scikit-learn xgboost matplotlib seaborn scipy yfinance pandas_datareader
```

The notebook retrieves macroeconomic market series programmatically. Availability and historical coverage may depend on the data providers at the time of execution.

---

## Limitations

- **Class imbalance:** crisis observations account for approximately 0.55% of the original dataset.
- **Undersampling:** the balanced training sample contains 6,028 observations, which may discard useful information from normal-bank observations.
- **False positives:** the tuned-model confusion matrix reports 7,466 false positives.
- **Macroeconomic proxies:** some macroeconomic indicators are proxies and may not fully represent the underlying economic concepts.
- **Historical test period:** the test period ends in 2024; performance on future data is unknown.
- **External shocks and regulation:** the model does not explicitly account for every regulatory change or unexpected macroeconomic shock.
- **Reproducibility:** source data is not included, and some external time series are retrieved dynamically.
- **Metric inconsistency:** the reported tuned Recall and confusion-matrix counts do not match; the final evaluation should be rerun before treating all reported metrics as definitive.

---

## Potential Improvements

1. Increase the number of normal-bank observations used in training.
2. Compare undersampling with approaches such as SMOTE, applying any resampling only within training folds.
3. Evaluate ensemble methods such as stacking.
4. Add SHAP for bank-level prediction explanations.
5. Incorporate regulatory events and additional macroeconomic indicators.
6. Reconcile the final confusion matrix and metric calculations.
7. Validate the model on a later out-of-time period when data becomes available.

---

## Conclusion

This project develops a machine learning pipeline for identifying potential deterioration in banks' financial health **two quarters ahead**. It combines Basel III and CAMELS-style financial ratios, dynamic indicators, macroeconomic variables and structural bank characteristics.

The tuned XGBoost model reports a Recall of **0.9109**, ROC-AUC of **0.9091** and PR-AUC of **0.1241** on the test set. These results are promising for an early-warning screening application, but the high false-positive count and the inconsistency between the reported Recall and confusion matrix should be resolved before drawing definitive conclusions.

The project is an academic prototype, not a production-ready banking supervision system.
