from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal

RAW_TOTAL = 7000
RAW_SEED = 42


def generate_flux_risk(n_samples: int, seed: int = 42) -> pd.DataFrame:
    """Build one labeled pool: correlated normals -> features -> noisy binary target + pitfalls."""
    rng = np.random.RandomState(seed)

    cov = [[1.0, 0.7, 0.3], [0.7, 1.0, 0.4], [0.3, 0.4, 1.0]]
    latent = multivariate_normal.rvs(mean=[0, 0, 0], cov=cov, size=n_samples, random_state=rng)

    v_delta = np.exp(latent[:, 0] * 0.5)
    s_latent = (latent[:, 1] ** 2) + rng.normal(0, 0.2, size=n_samples)
    k_entropy = latent[:, 2] * 2 + 5

    logic_score = v_delta * s_latent
    threshold = np.percentile(logic_score, 90)
    prob = 1.0 / (1.0 + np.exp(-(logic_score - threshold)))
    target = (rng.rand(n_samples) < prob).astype(int)

    mask = rng.rand(n_samples) < 0.35
    k_entropy_final = k_entropy.copy().astype(float)
    k_entropy_final[mask] = np.nan

    outlier_idx = rng.choice(n_samples, size=int(n_samples * 0.01), replace=False)
    v_delta = v_delta.copy()
    v_delta[outlier_idx] *= 10.0

    return pd.DataFrame(
        {
            "id": np.arange(1, n_samples + 1, dtype=int),
            "v_delta": v_delta,
            "s_latent": s_latent,
            "k_entropy": k_entropy_final,
            "target": target,
        }
    )


def main() -> None:
    root = Path(__file__).resolve().parent
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "full_labeled.csv"

    print("Generating FluxRisk-2026 raw pool...")
    df = generate_flux_risk(RAW_TOTAL, seed=RAW_SEED)
    df.to_csv(path, index=False)
    pos_rate = float(df["target"].mean())
    print(f"Wrote {path} ({len(df)} rows, positive rate {pos_rate:.4f})")


if __name__ == "__main__":
    main()
