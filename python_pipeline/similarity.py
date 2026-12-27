"""Pearson user-user similarity computation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import MIN_COMMON_ITEMS


def pearson_similarity_with_nan(
    vote_matrix_nan: pd.DataFrame,
    user1: Any,
    user2: Any,
    min_common_items: int = MIN_COMMON_ITEMS,
) -> float:
    """Return Pearson correlation on co-rated items, or 0 when too few overlap."""
    common_items = vote_matrix_nan.loc[user1].notna() & vote_matrix_nan.loc[user2].notna()
    if int(common_items.sum()) < min_common_items:
        return 0.0

    ratings1 = vote_matrix_nan.loc[user1, common_items]
    ratings2 = vote_matrix_nan.loc[user2, common_items]
    correlation = ratings1.corr(ratings2)
    if pd.isna(correlation):
        return 0.0
    return float(correlation)


def compute_similarity_matrix(
    vote_matrix_nan: pd.DataFrame,
    min_common_items: int = MIN_COMMON_ITEMS,
) -> np.ndarray:
    """Build the symmetric user-user similarity matrix used by the notebook."""
    users = list(vote_matrix_nan.index)
    num_users = len(users)
    similarity_matrix = np.zeros((num_users, num_users), dtype=float)

    for u in range(num_users):
        for v in range(u + 1, num_users):
            similarity = pearson_similarity_with_nan(
                vote_matrix_nan,
                users[u],
                users[v],
                min_common_items=min_common_items,
            )
            similarity_matrix[u, v] = similarity
            similarity_matrix[v, u] = similarity

    np.fill_diagonal(similarity_matrix, 1.0)
    return similarity_matrix
