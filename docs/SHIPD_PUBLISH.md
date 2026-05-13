# Shipd / GitHub publish checklist

Replace `https://github.com/VARUN3WARE/Shipd` with your real repository URL after you push this folder.

---

## GitHub

1. Create a new repository (e.g. `FluxRisk-2026`).
2. Push **this folder’s contents** as the repo root (or rename `FluxRisk-2026-publish` → `FluxRisk-2026` locally first).
3. Confirm [`LICENSE`](../LICENSE) and [`README.md`](../README.md) render on GitHub.

---

## Shipd — Dataset form

### Title (required)

```text
FluxRisk-2026 — synthetic tabular risk events (raw labeled pool)
```

### Description (required)

Copy the full contents of [`dataset_description.md`](dataset_description.md) into the description field. Optionally prepend:

```markdown
**Reproducibility:** Run `python generate_data.py` from the repository root to regenerate `raw/full_labeled.csv` (see README).
```

### Data files (required)

1. Locally run: `python generate_data.py`
2. Upload **`raw/full_labeled.csv`** as the raw dataset file (or zip containing only that file).

Do **not** upload `private/answers.csv` as part of the public dataset.

### License & source

| Field | What to enter |
|-------|----------------|
| License | **MIT** (matches [`LICENSE`](../LICENSE)) |
| Original source URL | **`https://github.com/YOUR_USERNAME/YOUR_REPO`** — the canonical link to **this** synthetic generator. **Do not** use a random Kaggle dataset URL unless you truly mirrored external data. |

In the dataset description, state clearly: *Author-generated synthetic data; not re-uploaded from Kaggle/Hugging Face.*

---

## Shipd — Challenge (separate flow)

Use [`problem_description.md`](problem_description.md) for the problem text, attach [`prepare.py`](../prepare.py), [`grade.py`](../grade.py), [`config.yaml`](../config.yaml), and rubrics from [`rubrics.md`](rubrics.md).

---

## Optional: commit prepared public CSVs

If you want clones to work **without** running `generate_data.py`, you can commit `dataset/public/train.csv`, `test.csv`, and `sample_submission.csv` after `prepare.py`. Keep `raw/full_labeled.csv` and `private/answers.csv` gitignored unless you accept label-reconstruction risk.
