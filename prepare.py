"""
Deterministic train/test split for FluxRisk-2026.
Reads raw/full_labeled.csv and writes Shipd-style public/ and private/ artifacts.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TRAIN_SIZE = 5000
TEST_SIZE = 2000
PREPARE_SEED = 42


def prepare(raw: Path, public: Path, private: Path) -> None:
    raw_path = raw / "full_labeled.csv"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Missing raw file: {raw_path}")

    df = pd.read_csv(raw_path)
    if len(df) != TRAIN_SIZE + TEST_SIZE:
        raise ValueError(f"Expected {TRAIN_SIZE + TEST_SIZE} rows in raw, got {len(df)}")

    need = {"id", "v_delta", "s_latent", "k_entropy", "target"}
    if need - set(df.columns):
        raise ValueError(f"Raw CSV must contain columns {sorted(need)}")

    train_df, test_df = train_test_split(
        df,
        train_size=TRAIN_SIZE,
        test_size=TEST_SIZE,
        stratify=df["target"],
        random_state=PREPARE_SEED,
        shuffle=True,
    )

    train_df = train_df.reset_index(drop=True).copy()
    test_df = test_df.reset_index(drop=True).copy()
    train_df["id"] = range(1, len(train_df) + 1)
    test_df["id"] = range(1, len(test_df) + 1)

    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)

    train_out = train_df[["id", "v_delta", "s_latent", "k_entropy", "target"]]
    test_features = test_df[["id", "v_delta", "s_latent", "k_entropy"]]
    answers = test_df[["id", "target"]].copy()

    sample = test_features[["id"]].copy()
    sample["target"] = 0

    train_out.to_csv(public / "train.csv", index=False)
    test_features.to_csv(public / "test.csv", index=False)
    sample.to_csv(public / "sample_submission.csv", index=False)
    answers.to_csv(private / "answers.csv", index=False)


def main() -> None:
    root = Path(__file__).resolve().parent
    prepare(root / "raw", root / "dataset" / "public", root / "private")


if __name__ == "__main__":
    main()
