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

## Task 3 — verified support-ticket demos

These user-selected examples are not existing tickets in the source dataset,
either as exact text or after the required text cleaning.

| Input | Command | Verified output |
|---|---|---|
| Tanglish slow-speed complaint | `python tickets.py "net romba slow ah iruku evening time"` | `slow_speed (1.00)` |
| English duplicate-payment complaint | `python tickets.py "I paid my broadband bill twice by mistake"` | `billing (0.97)` |
| Tamil-script-only message | `python tickets.py "உதவி"` | `needs_human (0.28) - send to a support agent` |
