"""Grade submissions for FluxRisk-2026 (binary F1)."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def _require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


def _as_binary_ints(s: pd.Series, col: str) -> np.ndarray:
    """Coerce to int 0/1; raise if non-finite or non-binary."""
    if not np.issubdtype(s.dtype, np.number):
        raise ValueError(f"Column {col} must be numeric")
    arr = s.astype(float).to_numpy()
    if not np.isfinite(arr).all():
        raise ValueError(f"Column {col} contains non-finite values")
    if np.any((arr != 0) & (arr != 1)):
        raise ValueError(f"Column {col} must contain only 0 and 1")
    return arr.astype(int)


def grade(submission: pd.DataFrame, answers: pd.DataFrame) -> float:
    """
    Score a submission against ground truth.

    Args:
        submission: Agent predictions (e.g. from submission.csv).
        answers: Ground truth from private/answers.csv.

    Returns:
        Binary F1 score (higher is better).

    Raises:
        ValueError: Invalid format, row count, or id mismatch.
    """
    _require_columns(submission, ["id", "target"], "submission")
    _require_columns(answers, ["id", "target"], "answers")

    if len(submission) != len(answers):
        raise ValueError(
            f"Submission has {len(submission)} rows; expected {len(answers)} (one per test id)."
        )

    sub = submission.sort_values("id").reset_index(drop=True)
    ans = answers.sort_values("id").reset_index(drop=True)

    if not sub["id"].equals(ans["id"]):
        raise ValueError("Submission id column does not match answers (order or set mismatch).")

    y_true = _as_binary_ints(ans["target"], "answers.target")
    y_pred = _as_binary_ints(sub["target"], "submission.target")

    return float(f1_score(y_true, y_pred, zero_division=0.0))
