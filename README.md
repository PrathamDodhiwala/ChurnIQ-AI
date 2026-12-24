# ChurnIQ — Customer Churn Prediction

Which customers are likely to leave, early enough for a retention team to
act? ChurnIQ trains and honestly evaluates churn classifiers on the public
**IBM Telco Customer Churn** sample and serves the chosen model in a small
Streamlit dashboard.

> **Data honesty:** the IBM sample describes 7,043 **fictional** telecom
> customers (26.5% churn). It is a published sample dataset, not data from a
> real company, and this is a portfolio project — not a production system.
> An earlier version of this repo used randomly generated data with no
> learnable signal; it was rebuilt on this labelled dataset in Dec 2026.

## What the data says

- Churn by contract: **42.7%** month-to-month (3,875 customers) vs **11.3%**
  one-year vs **2.8%** two-year.
- Churn by tenure: **52.9%** in months 0–6, falling to **9.5%** at 49+ months.
- Strongest model drivers (permutation importance): contract type, tenure,
  internet service, total charges.

## Method

- Features: demographics, services, contract, billing (19 features;
  `customerID` excluded). Blank `TotalCharges` on 11 tenure-0 rows set to 0.
- Preprocessing inside one scikit-learn `Pipeline`: median imputation +
  scaling for numeric features, most-frequent imputation + one-hot encoding
  for categorical features — fitted on training data only.
- Stratified 80/20 split (5,634 train / 1,409 test, seed 42).
- Three models compared: logistic regression (class-weighted), random
  forest (class-weighted), histogram gradient boosting. No SMOTE — at 26.5%
  positives, class weighting plus threshold choice is enough.
- Decision threshold chosen on out-of-fold **training** predictions
  (F1-optimal), never tuned on the test set.

## Results (hold-out test set, 1,409 customers)

| Model | ROC-AUC | PR-AUC | Threshold | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Logistic regression | 0.8416 | 0.6327 | 0.600 | 0.5399 | 0.7059 | 0.6118 |
| **Random forest (selected)** | **0.8416** | **0.6477** | **0.435** | **0.5217** | **0.8021** | **0.6322** |
| Hist. gradient boosting | 0.8328 | 0.6382 | 0.255 | 0.5185 | 0.7861 | 0.6249 |

Selected model confusion matrix: TP 300, FP 275, FN 74, TN 760 — it catches
80% of churners while flagging 575 of 1,409 customers for outreach. Whether
that trade-off pays depends on retention-offer cost vs customer value, which
this dataset cannot answer.

## How to run

```bash
pip install -r requirements.txt
python train_model.py     # retrains from data/, writes artifacts/ (git-ignored)
streamlit run app.py      # dashboard: KPIs, churn by contract, single-customer scoring
```

No trained model file is committed; `train_model.py` rebuilds it on setup
and prints the full metrics table, saving `artifacts/metrics.json`.

## Limitations

- Fictional sample data from one snapshot: no churn time window, no
  usage/support history, no guarantee features were recorded before churn.
- Single random split; metrics would move slightly with another split.
- Probabilities rank risk; they are not calibrated guarantees for an
  individual customer, and no retention ROI is estimated.

## Data source

IBM Telco Customer Churn sample, from
[IBM/telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d)
(Apache License 2.0). See `data/README.md` for provenance and checksum.

**Author:** Pratham Dodhiwala
