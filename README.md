# Customer Lifetime Value Prediction Using Machine Learning

**CS 746 – Principles of Data Science | Final Project**
Author: Soniya Sah · Instructor: Dr. Shruti Kshirsagar

## Overview
Predicts customer value from e-commerce transactions using the
[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
(99,441 orders, 2016–2018).

Key findings:
- The proposal's original setup (total revenue predicted from same-period monetary features) is **target leakage**: R² = 1.000.
- Under a valid **temporal design** (features before 2 Mar 2018, target = revenue in the next 180 days), exact CLV is not predictable (R² ≈ 0), because 97% of customers buy only once.
- A tuned **binary repurchase classifier** (Logistic Regression) reaches PR-AUC 0.034 (95% CI 0.023–0.060), **2.9× random**, consistently across four cutoff dates.
- Customers with 3+ orders and a purchase in the last 90 days generate **37× the average future revenue** (95% CI 13.5–74.8×).

## Repository contents
| Path | Contents |
|---|---|
| `CLV_Prediction_Olist.ipynb` | Full pipeline: cleaning, EDA, features, leakage check, regression, classification, tuning, robustness, K-means, error analysis |
| `figures/` | All figures used in the report |
| `results/` | All result tables (CSV) |
| `requirements.txt` | Python dependencies |

## How to run
1. Open the notebook in Google Colab: File → Open notebook → GitHub → paste this repo URL.
2. Runtime → Run all (about 15–25 minutes).
3. The dataset downloads automatically via `kagglehub`; no Kaggle login needed.

To run locally: `pip install -r requirements.txt`, then `jupyter notebook`.

Random seed: 42 (results are reproducible).

## AI tool disclosure
Claude was used to help draft and debug the code. All results were produced by running this notebook on the real dataset and checked against its outputs.
