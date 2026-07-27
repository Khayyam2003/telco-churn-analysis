# Telco Customer Churn — Analysis & Predictive Model

## 1. Understanding of the problem

A telecom operator is losing customers and wants to know **why**, and wants a way to flag customers who
are likely to leave so retention efforts can be targeted before they churn rather than after. This is a
binary classification problem (`Churn`: Yes/No) where the business value is twofold: (a) explaining the
*drivers* of churn in terms a retention team can act on, and (b) producing a model that scores each
customer's churn risk. Because retention offers cost money, the analysis treats **recall on the churn
class** (catching actual churners) and **precision on the churn class** (not wasting offers on customers
who wouldn't have left anyway) as the metrics that matter most — not raw accuracy.

## 2. Important data-quality issues discovered

All checks were run in code against the raw CSV before any cleaning (see notebook Section 3):

- **`TotalCharges` was stored as text, not a number.** 11 rows contained a blank/whitespace value. In
  every one of these rows `tenure == 0` — these are brand-new customers who haven't been billed a full
  cycle yet, so the blank is a legitimate "not yet available" value rather than corrupted data. Fixed by
  coercing to numeric and filling with `0`.
- **Redundant categorical labels.** `MultipleLines`, `OnlineSecurity`, `OnlineBackup`,
  `DeviceProtection`, `TechSupport`, `StreamingTV`, and `StreamingMovies` each carried a third category
  (`"No phone service"` / `"No internet service"`) that duplicates information already present in
  `PhoneService` / `InternetService`. Collapsed to a plain `"No"` to avoid multicollinearity and an
  inflated encoded feature space.
- **Inconsistent typing.** `SeniorCitizen` was an integer 0/1 flag while every other Yes/No attribute was
  a string — standardized to `"Yes"`/`"No"` so all binary flags are handled the same way.
- **No duplicate customer records**, no out-of-range numeric values (tenure, `MonthlyCharges`,
  `TotalCharges` all fall within plausible bounds), and no missing values in any other column.
- `customerID` is a random account key with no predictive value — retained only as a reference/index,
  excluded from the model's feature matrix.

## 3. Major preprocessing & feature-engineering decisions

- Binary Yes/No columns were label-encoded (0/1); multi-category nominal columns
  (`Contract`, `PaymentMethod`, `InternetService`, plus two engineered categoricals — see below) were
  one-hot encoded.
- Numeric columns were standardized (zero mean / unit variance) before fitting the logistic regression.
- Split: 80/20 train/test, **stratified** on `Churn` so the ~26.5% churn rate is preserved in both sets.

**Eight engineered features** (5+ required):

1. `tenure_group` — lifecycle bucket (0–12, 13–24, 25–48, 49–60, 61–72 months); captures the non-linear
   "early tenure = high risk" pattern better than a raw number.
2. `num_addon_services` — count of the 6 optional add-ons a customer has adopted; a single stickiness
   score.
3. `has_internet_no_protection` — flag for customers with internet but neither `OnlineSecurity` nor
   `TechSupport`; the specific at-risk segment surfaced by EDA.
4. `avg_charge_per_service` — `MonthlyCharges` divided by number of services held; approximates
   value-for-money rather than raw spend.
5. `charge_deviation` — `TotalCharges − (tenure × MonthlyCharges)`; large negative values suggest a
   recent rate increase (e.g. an expired promotion) relative to billing history.
6. `family_status` — combines `Partner` + `Dependents` into one categorical (`Alone`, `Partner_only`,
   `Dependents_only`, `Family`), since household structure as a combination is more informative than the
   two flags independently.
7. `is_new_customer` — binary flag for `tenure ≤ 6` months, isolating the highest-risk window explicitly.
8. `automatic_payment` — binary flag for automatic vs manual payment methods.

## 4. Model results and evaluation metrics

Two models were trained on the same engineered feature set, both with `class_weight='balanced'` to
correct for the ~26.5% / 73.5% class imbalance:

| Model | Accuracy | Churn Precision | Churn Recall | Churn F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** (primary) | 0.74 | 0.51 | 0.80 | 0.63 | 0.845 |
| Random Forest (comparison) | 0.77 | 0.55 | 0.76 | 0.64 | 0.845 |

Both models reach the same ROC-AUC (0.845); the Random Forest edges out slightly on precision/accuracy
while Logistic Regression has slightly higher recall. **Logistic Regression was kept as the primary
model** because its coefficients are directly interpretable for the business explanation, per the brief's
guidance that a simple, well-understood model is preferable to a marginally more complex one when the
gain is small. Given the business context (a missed churner is more costly than a wasted retention
offer), the higher-recall Logistic Regression is arguably the more useful choice, though this is a
threshold/business-cost decision the company should tune.

## 5. Most important churn-related findings

1. **Contract type is the strongest lever** — month-to-month customers churn far more than one- or
   two-year customers, who are locked into a commitment period.
2. **The first months of the relationship are the highest-risk window** — churn is concentrated among
   low-tenure customers.
3. **Fiber optic customers churn more than DSL or no-internet customers**, plausibly a
   price-vs-perceived-value issue since fiber is the most expensive tier.
4. **Customers without protective add-ons (`OnlineSecurity`, `TechSupport`) churn more** — a concrete,
   actionable at-risk segment.
5. **Manual/electronic-check payers churn more than customers on automatic payment**, a convenience and
   engagement signal.

## 6. Limitations of the analysis

- Single snapshot data — no history of behaviour leading up to churn, so the model predicts churn *risk*,
  not *timing*.
- No customer-service, complaint, network-quality, or competitor-pricing data, which likely explain some
  of the churn the model can't capture.
- `charge_deviation` assumes a stable per-month rate over the customer's tenure; actual historical
  discounts/promotions aren't captured explicitly, so it's an approximation.
- The model was kept intentionally simple per the brief; further gains are available from hyperparameter
  tuning, probability-threshold calibration against a specific retention budget, and richer behavioural
  data if it becomes available.

## 7. Recommendations

1. **Incentivise longer contracts**, especially for newly onboarded, month-to-month customers — e.g. a
   discount or bundled add-on in exchange for moving to a 1-year term.
2. **Build a structured early-tenure retention program** (first ~3–6 months) — proactive check-ins,
   starter promotions, or a dedicated onboarding support touchpoint.
3. **Bundle/promote `OnlineSecurity`/`TechSupport` with fiber plans** and review fiber pricing for
   value-for-money; use the model's churn score to prioritise outreach to customers who have internet but
   no protection add-ons and are on manual payment.

## Files in this submission

- `telco_churn_analysis.ipynb` — full, executed, end-to-end notebook (data audit → cleaning → EDA →
  feature engineering → modelling → evaluation → interpretation).
- `WA_Fn-UseC_-Telco-Customer-Churn.csv` — original source dataset (unmodified; all cleaning happens in
  code inside the notebook).
- `README.md` — this file.

## Reproducing

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter nbconvert --to notebook --execute --inplace telco_churn_analysis.ipynb
```

The notebook runs from the original CSV to the final evaluation with no manual data edits at any step.
