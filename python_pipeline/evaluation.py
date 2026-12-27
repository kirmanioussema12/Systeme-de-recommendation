"""Evaluation helpers connecting the learned recommender to the held-out split."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import K_NEIGHBORS
from .recommender import UserBasedRecommender


def evaluate_on_test(
    recommender: UserBasedRecommender,
    test_data: pd.DataFrame,
    *,
    k: int = K_NEIGHBORS,
) -> dict[str, float | int]:
    """Compute RMSE, MAE, and coverage for rated test pairs."""
    if test_data.empty:
        return {"n_test": 0, "n_scored": 0, "coverage": 0.0, "rmse": float("nan"), "mae": float("nan")}

    actual: list[float] = []
    predicted: list[float] = []
    for row in test_data.itertuples(index=False):
        if row.user_id in recommender.user_index and row.item_id in recommender.vote_matrix_nan.columns:
            score = recommender.predict_rating(row.user_id, row.item_id, k)
        else:
            score = float("nan")
        actual.append(float(row.rating))
        predicted.append(float(score))

    actual_arr = np.asarray(actual)
    predicted_arr = np.asarray(predicted)
    mask = ~np.isnan(predicted_arr)
    if not mask.any():
        return {
            "n_test": int(len(test_data)),
            "n_scored": 0,
            "coverage": 0.0,
            "rmse": float("nan"),
            "mae": float("nan"),
        }

    error = predicted_arr[mask] - actual_arr[mask]
    return {
        "n_test": int(len(test_data)),
        "n_scored": int(mask.sum()),
        "coverage": float(mask.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
    }
