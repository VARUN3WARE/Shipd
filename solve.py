from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATASET_PUBLIC = ROOT / "dataset" / "public"
LEGACY_PUBLIC = ROOT / "public"


def _public_dir() -> Path:
    if DATASET_PUBLIC.joinpath("train.csv").is_file():
        return DATASET_PUBLIC
    if LEGACY_PUBLIC.joinpath("train.csv").is_file():
        return LEGACY_PUBLIC
    return DATASET_PUBLIC


def solve() -> None:
    print("--- FluxRisk-2026 Baseline Solver ---")
    pub = _public_dir()
    train_path = pub / "train.csv"
    test_path = pub / "test.csv"

    if not train_path.is_file():
        print(f"Error: {train_path} not found. Run: python generate_data.py && python prepare.py")
        return

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X = train_df.drop(columns=["id", "target"])
    y = train_df["target"]
    X_test = test_df.drop(columns=["id"])

    imputer = SimpleImputer(strategy="mean")
    X_imputed = imputer.fit_transform(X)
    X_test_imputed = imputer.transform(X_test)

    X_train, X_val, y_train, y_val = train_test_split(
        X_imputed, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training Random Forest baseline...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred_val = model.predict(X_val)
    score = f1_score(y_val, y_pred_val)

    print("\n--- Validation Results ---")
    print(f"F1-Score: {score:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_val, y_pred_val))

    print("\nGenerating submission...")
    test_preds = model.predict(X_test_imputed)

    submission = pd.DataFrame({"id": test_df["id"], "target": test_preds})

    working = ROOT / "working"
    working.mkdir(parents=True, exist_ok=True)
    out = working / "submission.csv"
    submission.to_csv(out, index=False)
    print(f"Submission saved to {out}")


if __name__ == "__main__":
    solve()
