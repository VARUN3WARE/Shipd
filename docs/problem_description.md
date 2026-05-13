# FluxRisk-2026: Intraday anomaly detection (challenge)

## Overview

You are given tabular monitoring features for independent events (this is **not** a sequence prediction task). Each row describes volatility (`v_delta`), a nonlinear signal (`s_latent`), and an entropy-related measure (`k_entropy`) that may be missing. The goal is to predict whether a **risk event** occurred (`target` = 1) for each row in the test set.

The positive class is the minority (about **20%** of rows in the prepared train split; the test split is stratified to a similar rate). Models should account for **imbalance** and **nonlinear interactions** between features.

## Evaluation

Submissions are scored with **binary F1** (sklearn `f1_score` with default `average='binary'`). Higher is better; perfect score is 1.0.

```python
from sklearn.metrics import f1_score

def evaluate(y_true, y_pred):
    return f1_score(y_true, y_pred, zero_division=0.0)
```

## Dataset (solver view)

After `prepare.py`, solvers see under `public/`:

| File | Rows | Description |
|------|------|-------------|
| `train.csv` | 5000 | `id`, `v_delta`, `s_latent`, `k_entropy`, `target` |
| `test.csv` | 2000 | `id`, `v_delta`, `s_latent`, `k_entropy` (no labels) |
| `sample_submission.csv` | 2000 | Two columns: `id`, `target` (placeholder zeros) |

### Features

| Column | Type | Description |
|--------|------|-------------|
| `id` | int | Unique row id within each split (train ids and test ids are independent 1…N ranges). |
| `v_delta` | float | Volatility-related signal; includes injected heavy-tailed outliers (~1% of rows). |
| `s_latent` | float | Nonlinear transform of latent factors; interacts with `v_delta` in the generative label rule. |
| `k_entropy` | float | Auxiliary signal; **about 35%** of values are missing (empty/NaN in CSV). |
| `target` | int | 0 = normal, 1 = risk event. Present only in `train.csv`. |

## Submission

Submit a CSV named `submission.csv` with **exactly** 2000 data rows plus a header, columns:

| Column | Type | Description |
|--------|------|-------------|
| `id` | int | Must match `test.csv` ids (1 through 2000). |
| `target` | int | Must be 0 or 1 for each test row. |

**Requirements**

- Header row present.
- Exactly **2000** rows (one per test `id`).
- No duplicate `id` values.
- `target` values restricted to **0** or **1**.

## Source

Synthetic benchmark; see [`dataset_description.md`](dataset_description.md) and [`generate_data.py`](../generate_data.py) for the generation recipe. License: MIT.
