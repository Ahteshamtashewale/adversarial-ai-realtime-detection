# Financial transaction attack and defense lab

This is an educational simulation. The supplied CSV files are synthetic and contain no real customer or payment information. Do not use this demo model to approve, block, or investigate real financial transactions.

## Included datasets

- `data/financial_transactions_demo.csv` — 60 labeled sample transactions for the standard demonstration.
- `data/financial_transactions_stress_test.csv` — 24 labeled, more ambiguous transactions for a small stress test.

Both datasets are deliberately small. They are suitable for exploring the UI and attack/defense workflow, not for drawing reliable conclusions about real-world fraud detection.

## CSV schema

All feature columns must be numeric. `transaction_id` is optional and kept in the result export.

| Column | Meaning | Allowed range |
| --- | --- | ---: |
| `amount` | Transaction amount in synthetic units | 0–5000 |
| `merchant_risk_score` | Synthetic merchant risk score | 0–1 |
| `transactions_last_hour` | Recent transaction count | 0–50, whole number |
| `distance_from_home_km` | Distance from the account's usual location | 0–5000 |
| `account_age_days` | Account age | 0–3650, whole number |
| `failed_attempts` | Recent failed payment/authentication attempts | 0–20, whole number |
| `device_risk_score` | Synthetic device risk score | 0–1 |
| `is_international` | International transaction indicator | 0 or 1 |
| `is_weekend` | Weekend indicator | 0 or 1 |
| `is_fraud` | Ground-truth class: 0 legitimate, 1 fraud | 0 or 1 |

Uploaded files must contain at least 20 rows and at least 5 examples of each class.

## What the lab does

1. Splits labeled rows into train and holdout sets.
2. Trains a logistic-regression baseline fraud detector.
3. Uses the selected FGSM, PGD, or score-query random-search evasion attack against labeled fraud rows. Perturbations are bounded as a fraction of each feature's allowed range. The toy threat model changes transaction amount, transaction velocity, distance, failed attempts, and device risk only.
4. Applies the selected defense: `None`, adversarial training with perturbed fraud examples, or fixed synthetic risk guardrails.
5. Reports clean fraud recall and evasion success on holdout rows and offers a CSV export containing model predictions, guardrail alerts, and perturbed feature values.

This threat model simplifies attacker capabilities, transaction behavior, and fraud labels. It is not a financial security assessment and is not a substitute for privacy, compliance, or production model validation.