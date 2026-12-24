# Dataset provenance — IBM Telco Customer Churn

- **File:** `Telco-Customer-Churn.csv` (also copied to `../repo/data/`)
- **Source URL:** https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- **Source repository:** IBM/telco-customer-churn-on-icp4d (Apache License 2.0)
- **Downloaded:** 2026-12-25
- **SHA-256:** 16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91
- **Verified shape:** 7,043 rows × 21 columns; churn rate 26.5% (1,869 Yes / 5,174 No)

## Honest framing

This is IBM's public **sample** dataset. The customers are **fictional** — it is
not data from a real operating telecom company, and results must not be
presented as production or client results. Unlike the previous ChurnIQ
dataset (randomly generated with churn drawn independently, so features
carried no signal), this labelled sample has genuine structure: churn is
42.7% for month-to-month contracts vs 2.8% for two-year contracts, and
52.9% in the first 6 months of tenure vs 9.5% after 49+ months.

Known quirks: 11 rows have a blank `TotalCharges` (all tenure 0, not yet
billed); the training script sets those to 0. `customerID` is an identifier
and is never used as a feature.
