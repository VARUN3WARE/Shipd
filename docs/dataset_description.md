# Dataset Description: FluxRisk-2026 (raw)

## Overview

FluxRisk-2026 raw data is **fully synthetic**. Rows represent independent monitoring events (not a sequential time index). Labels are generated from a **correlated multivariate normal** latent vector mapped through nonlinear transforms, then passed through a **logistic** label mechanism with controlled imbalance. Missing values and outliers are injected with fixed randomness for reproducibility.

**License:** MIT. Safe to redistribute with the provided generation script.

## File Structure

| Path | Description |
|------|-------------|
| `raw/full_labeled.csv` | Single labeled table produced by `generate_data.py`. All columns used by `prepare.py` to build challenge splits. |

`prepare.py` (challenge artifact, not part of the raw upload) reads this file and writes solver-facing `train.csv` / `test.csv` / `sample_submission.csv` plus non-public `answers.csv`.

## Features

| Column | Type | Description |
|--------|------|-------------|
| `id` | int | Row index in the raw pool (1 … N). Reassigned to per-split ids during `prepare.py`. |
| `v_delta` | float | Volatility-related signal (log-normal scale). A random 1% subset is multiplied by 10 as injected outliers. |
| `s_latent` | float | Squared latent plus small Gaussian noise; interacts multiplicatively with `v_delta` in the label rule. |
| `k_entropy` | float | Linear transform of latent factor; **35%** of values set to NaN at random in generation. |
| `target` | int | Binary label (0/1) from logistic flip using `v_delta * s_latent` vs a data-dependent threshold. |

## Notes

- Generation is **deterministic** given `numpy` seed inside `generate_flux_risk` in `generate_data.py`.
- The raw file contains **all labels**; treat it as creator-only material (do not publish alongside `prepare.py` to solvers, or they can reproduce `private/answers.csv`). Challenge `test.csv` never includes `target`; evaluation labels live only in `private/answers.csv` after `prepare.py` runs.
- Domain framing (financial monitoring) is fictional; the statistical structure is what the benchmark tests.
