# Malligai Fibernet - AI/ML Developer Assessment

Independent project for the COTPOT JRBA Section 2 AI/ML Developer assessment.
The official starter datasets and buggy `ml_utils.py` are preserved unchanged
in the initial commit.

## Commands

| Script | Purpose | Run from the repository root |
|---|---|---|
| `prep.py` | Clean customer data and create exploratory charts | `python prep.py` |
| `train.py` | Compare churn models and evaluate fairness | `python train.py` |
| `tickets.py` | Classify a support ticket | `python tickets.py "ticket text"` |

## Setup

Use Python 3.10-3.13. Install the permitted dependencies with
`python -m pip install -r requirements.txt`, then run tests with
`python -m pytest -v`.
