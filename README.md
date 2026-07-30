# TeleConnect Customer Churn Prediction
**Using Logistic Regression, Random Forest, XGBoost, Chi-Square, and T-tests to predict which customers are about to leave — and give David Chen's Retention team time to act.**

---

## The Business Problem

TeleConnect Communications is losing 27.1% of its 7,043 active customers every year. Each churned customer costs the company $350 to replace with a new acquisition — over $80,000 a year in replacement cost alone, before counting the revenue lost during the gap.

David Chen, Head of Retention, needed a model that flags at-risk customers **before** they leave, so his team can intervene with a retention offer rather than simply absorbing the loss. His target: catch at least 50% of churners, worth an estimated $40,000 in annual savings.

This project delivers a working churn prediction model, an explanation of what drives churn, and a Power BI dashboard David's team can use to prioritize outreach.

---

## Methodology

The dataset of 7,043 customers and 21 columns was loaded and checked for missing values and duplicate customer IDs — none were found, so no rows needed to be dropped. Categorical features were encoded two ways: five binary columns (`gender`, `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`) were label encoded, and ten multi-class columns (`Contract`, `PaymentMethod`, `InternetService`, and six service add-ons) were one-hot encoded, expanding the feature set to 30 columns. The three numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`) were standardised with `StandardScaler`. Data was split 80/20 using a **stratified** split so both the training and test sets preserved the 27.1% churn ratio exactly.

Exploratory analysis tested five specific questions: churn by contract type, churn by tenure, churn by payment method (validated with a **Chi-Square test**), correlation between numerical features and churn, and whether `MonthlyCharges` differs significantly between churners and non-churners (validated with **Welch's t-test**, since the two groups' variances are not assumed equal).

Three classifiers were trained — **Logistic Regression**, **Random Forest**, and **XGBoost** — each configured to correct for the 27/73 class imbalance (`class_weight='balanced'` / `scale_pos_weight`), because an uncorrected model was shown to catch only 9.1% of churners despite 71.8% accuracy. All three models were evaluated on Accuracy, Precision, Recall, F1, and ROC-AUC, with **Recall prioritised** as the business-critical metric, since a missed churner (False Negative) costs TeleConnect a full $350 replacement, while a false alarm (False Positive) only costs a low-cost retention offer. As a bonus check, **SMOTE** oversampling was tested against an unweighted Random Forest baseline to confirm it, too, can fix the imbalance problem (Recall rose from 9.1% to 55.6%).

---

## Key Findings

- **Logistic Regression is the best model for this task, catching 73.4% of churners** (Recall), comfortably above David's 50% target — with 40.5% precision and a ROC-AUC of 0.709. Random Forest (64.8% Recall) and XGBoost (67.4% Recall) were close behind.
- **Month-to-month contracts churn at 37.6%** — roughly 2.5x the rate of one-year (13.6%) or two-year (15.1%) contracts. Contract type is the single strongest predictor in the model, confirming that lock-in, not price, is the biggest lever TeleConnect has over churn.
- **New customers are the highest-risk group**: those in their first 12 months churn at 38.8%, compared to 23.6%–25.6% for every later tenure band. The first year is where a retention effort has the most to gain.
- **Electronic check payers churn at 32.1%**, the highest of any payment method, and this is statistically significant (Chi-Square, χ²=51.45, p<0.001) — not explainable by chance.
- **Churners pay $71.27/month on average vs $67.21 for customers who stayed** — a small but statistically significant gap (Welch's t-test, p<0.001). Price plays a role, but a modest one compared to contract type.
- **An uncorrected model is nearly useless for this task**: a naive Random Forest with no imbalance handling reaches 71.8% accuracy but catches only 9.1% of churners. Both `class_weight='balanced'` and SMOTE oversampling fix this — SMOTE alone lifts Random Forest Recall from 9.1% to 55.6%.
- **The top 5 features driving churn** (Random Forest importance) are: having a one-year contract, MonthlyCharges, tenure, having a two-year contract, and TotalCharges — together describing a customer's commitment level and financial relationship with the company, not price in isolation.

---

## Tools Used

| Tool | Purpose |
|------|---------|
| Python 3.12 | Core analysis language |
| pandas / numpy | Data loading, cleaning, and transformation |
| matplotlib & seaborn | All visualisations |
| scikit-learn | Encoding, scaling, Logistic Regression, Random Forest, metrics |
| xgboost | Gradient-boosted classifier |
| imbalanced-learn | SMOTE oversampling (bonus section) |
| scipy | Chi-Square test, Welch's t-test |
| Power BI Desktop | Interactive 2-page dashboard |
| Jupyter Notebook | Reproducible analysis environment |

---

## Limitations of This Analysis

**These are not afterthoughts — they are important caveats that affect how findings should be used.**

### Data Limitations

- **This is a 2010s-style static snapshot, not a live feed.** The dataset captures each customer's status at one point in time. It cannot tell us when in the year a customer churned, whether churn risk is seasonal, or how a customer's RFM-style behaviour evolved leading up to their decision to leave.
- **No demographic detail beyond gender, senior citizen status, partner, and dependents.** We don't know income, occupation, or the reason a customer signed up in the first place — this limits how personalised a retention offer can be.
- **`TotalCharges` is partly a function of `tenure`** (longer-tenured customers have naturally billed more overall), so its independent contribution to churn is harder to interpret than it first appears — a caveat also visible in the weak individual correlations in Part B4 despite the strong Random Forest importance ranking.
- **We only observe customers who signed up.** The dataset says nothing about prospects who never converted, or customers who churned before this snapshot began — we cannot generalise to "why people don't choose TeleConnect" from this data.

### Methodological Limitations

- **Precision is a real trade-off, not a rounding error.** At 40.5% precision, roughly 6 in 10 customers the model flags as "at risk" will not actually churn. This is an intentional trade-off given the cost asymmetry (a missed churner costs far more than a wasted offer), but it means retention outreach should stay low-cost per contact (a call, a small loyalty perk) rather than large discounts, since the model will over-flag by design.
- **`class_weight='balanced'` and SMOTE are both valid but different fixes**, and they do not always agree — in this dataset, class-weighting outperformed SMOTE on Recall (73.4% vs 55.6% on a comparable Random Forest). This is dataset-specific; another dataset might show the opposite. Neither should be treated as a universally superior technique.
- **Feature importance shows correlation-with-the-model, not causation.** Random Forest importance tells us which features the model leans on to make predictions — it does not prove that, say, switching a customer to a two-year contract *causes* them to stay. A/B testing a real contract offer would be needed to establish causal impact.
- **The model was tuned once with fixed hyperparameters** (e.g., `max_depth=8` for Random Forest, `learning_rate=0.05` for XGBoost) rather than through exhaustive grid/randomised search. A more thorough hyperparameter search could plausibly improve Recall or Precision further.
- **Threshold is fixed at 0.5.** All Recall/Precision figures use each model's default classification threshold. David's team could choose a lower threshold to catch even more churners at the cost of more false alarms — this is a policy decision, not a modelling one, and is best made together with the Retention team based on their outreach capacity.

---

## What This Analysis Does NOT Tell Us

- **Why any individual customer churned.** The model identifies statistical risk factors, not the specific reason (a competitor's offer, a bad support experience, a life change) behind any one customer's decision.
- **Whether these risk factors will hold next quarter.** Churn drivers can shift as TeleConnect's competitors, pricing, or service quality change — this model should be retrained periodically, not treated as permanent.
- **The actual ROI of a retention campaign.** Catching 73.4% of churners in a test set does not guarantee the same customers will accept a retention offer, or that the offer will be profitable — that requires a live pilot with a control group.
- **Anything about customer satisfaction.** A customer who stays is not necessarily a happy customer; a customer who leaves is not necessarily an unhappy one. Churn and satisfaction are correlated but distinct concepts.
- **Profitability, only churn probability.** `MonthlyCharges` and `TotalCharges` are billing figures, not margin — a "high-value" customer by revenue could be low-margin once support and infrastructure costs are considered.

---

## How to Reproduce This Work

### Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy xgboost imbalanced-learn jupyter
```

### Steps

1. Place `telco_churn.csv` in the same folder as `TeleConnect_Churn_Analysis.ipynb`
2. Open and run the notebook:
   ```bash
   jupyter notebook TeleConnect_Churn_Analysis.ipynb
   ```
3. Run all cells in order (Cell → Run All)
4. The notebook will generate `telco_churn_predictions.csv` and `feature_importance.csv` in the same directory
5. Open the Power BI dashboard and point its data source to `telco_churn_predictions.csv` (Page 1 & 2) and `feature_importance.csv` (Page 2, feature importance chart) — see `PowerBI_Build_Guide.md` for the exact steps and figures to use

### Expected outputs
- `telco_churn_predictions.csv` — 1,409 rows (the test set) with `Churn_Predicted`, `Churn_Probability`, and `Tenure_Band` columns appended, matching the Power BI Guide's export pattern
- `feature_importance.csv` — top 10 features and their Random Forest importance scores
- All visualisations rendered inline in the notebook
- Console output documenting churn rate, statistical test results, and model comparison metrics at each step

### Notes
- Python 3.9+ required
- Random seed is fixed (`random_state=42`) throughout — results are fully reproducible
- Execution time: approximately 30–45 seconds on a standard laptop

---

## Reasoning, Not Just Code

Every decision in the notebook is documented in a markdown cell before the code that implements it. Class imbalance is treated as a first-class concern from Part A2 onward — flagged before modelling begins, then demonstrated concretely in Part C with a naive baseline that fails despite high accuracy. Recall is chosen over Accuracy as the headline metric, and the reasoning (cost asymmetry between False Negatives and False Positives) is explained rather than asserted. Statistical tests (Chi-Square, Welch's t-test) are used to separate real patterns from noise, and their results — significant or not — are reported honestly. Feature importance is interpreted in plain business language for David Chen, not left as a raw chart. Limitations are treated as part of the deliverable, not an afterthought: what the model can and cannot tell David is stated explicitly so the Retention team knows exactly how much weight to put on it.

---

*Capstone Programme · Week 3 · Customer Churn Prediction · Supervisor: Mohamed Adnan*
