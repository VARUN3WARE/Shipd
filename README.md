# FluxRisk-2026

Synthetic **tabular** benchmark for binary risk classification: correlated Gaussian latents, nonlinear features, **~35%** missing values in `k_entropy`, **~1%** outliers in `v_delta`, and minority positives (~**20%** after the standard stratified split).

**License:** [MIT](LICENSE). **Source:** author-generated synthetic data in this repository (not scraped from Kaggle/Hugging Face).

## Quick start

```bash
cd FluxRisk-2026-publish   # or rename after clone
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python generate_data.py   # creates raw/full_labeled.csv (gitignored)
python prepare.py         # creates dataset/public/* and private/answers.csv
python solve.py           # writes working/submission.csv
```

Or open [`solution.ipynb`](solution.ipynb) (reads `./dataset/public/`, writes `./working/submission.csv`).

## Repository layout

| Path | Purpose |
|------|---------|
| `generate_data.py` | Deterministic raw pool → `raw/full_labeled.csv` |
| `prepare.py` | `prepare(raw, public, private)` → challenge splits |
| `grade.py` | Binary F1 vs `private/answers.csv` |
| `config.yaml` | Metric direction (maximize) |
| `docs/dataset_description.md` | Text for dataset / platform description |
| `docs/problem_description.md` | Full challenge-style spec |
| `docs/rubrics.md` | Initial grading rubrics |
| [`docs/SHIPD_PUBLISH.md`](docs/SHIPD_PUBLISH.md) | Copy-paste fields for Shipd (title, description, license, source URL) |

**Security note:** `raw/full_labeled.csv` and `private/answers.csv` are **gitignored**. Do not commit them if `prepare.py` uses public fixed seeds and you want to avoid trivial answer reconstruction. For GitHub you can still commit **`dataset/public/*.csv`** after `prepare.py` so solvers can train without generating raw locally (optional).

## Shipd / publishing

After you create the GitHub repo, set **Original source URL** to your repo URL (see [`docs/SHIPD_PUBLISH.md`](docs/SHIPD_PUBLISH.md)). Do **not** use a placeholder Kaggle URL for synthetic data.

## Citation

If you use this benchmark, cite the repository URL and commit hash.
