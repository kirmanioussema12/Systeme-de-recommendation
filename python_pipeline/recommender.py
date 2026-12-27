"""User-based k-nearest-neighbour rating prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import K_NEIGHBORS, MIN_COMMON_ITEMS
from .similarity import compute_similarity_matrix


class UserBasedRecommender:
    """Predict missing ratings using positive Pearson-similarity neighbours.

    Parameters mirror the notebook globals (``vote_matrix_nan``,
    ``similarity_matrix``, ``k``, ``min_common_items``) while keeping them
    encapsulated so the pipeline does not rely on module-level state.
    """

    def __init__(
        self,
        vote_matrix_nan: pd.DataFrame,
        *,
        min_common_items: int = MIN_COMMON_ITEMS,
        similarity_matrix: np.ndarray | None = None,
    ) -> None:
        self.vote_matrix_nan = vote_matrix_nan
        self.min_common_items = min_common_items
        self.user_ids = list(vote_matrix_nan.index)
        self.user_index = {user_id: idx for idx, user_id in enumerate(self.user_ids)}
        self.similarity_matrix = (
            similarity_matrix
            if similarity_matrix is not None
            else compute_similarity_matrix(
                vote_matrix_nan, min_common_items=min_common_items
            )
        )

    def get_k_nearest_neighbors(self, user_id: Any, k: int = K_NEIGHBORS) -> list[int]:
        """Return positional indices of up to ``k`` positive-similarity users."""
        if user_id not in self.user_index:
            raise KeyError(f"Unknown user_id: {user_id}")
        user_pos = self.user_index[user_id]
        similarities = self.similarity_matrix[user_pos]
        # Descending similarity, excluding self/zero/negative neighbours.
        sorted_neighbors = np.argsort(similarities)[::-1]
        positive_neighbors = [
            int(neighbor)
            for neighbor in sorted_neighbors
            if int(neighbor) != user_pos and similarities[neighbor] > 0
        ]
        return positive_neighbors[:k]

    def predict_rating(
        self,
        user_id: Any,
        item_id: Any,
        k: int = K_NEIGHBORS,
    ) -> float:
        """Predict one user-item rating as a similarity-weighted neighbour mean."""
        if item_id not in self.vote_matrix_nan.columns:
            raise KeyError(f"Unknown item_id: {item_id}")
        user_pos = self.user_index[user_id]
        neighbors = self.get_k_nearest_neighbors(user_id, k)
        numerator = 0.0
        denominator = 0.0

        for neighbor_pos in neighbors:
            neighbor_id = self.user_ids[neighbor_pos]
            rating = self.vote_matrix_nan.loc[neighbor_id, item_id]
            if pd.isna(rating):
                continue
            similarity = self.similarity_matrix[user_pos, neighbor_pos]
            numerator += similarity * float(rating)
            denominator += similarity

        if denominator == 0:
            return float("nan")
        return numerator / denominator

    def predict_all_ratings(self, k: int = K_NEIGHBORS) -> pd.DataFrame:
        """Fill only missing cells of a copy of the NaN rating matrix."""
        predicted_matrix = self.vote_matrix_nan.copy()
        for user_id in self.vote_matrix_nan.index:
            for item_id in self.vote_matrix_nan.columns:
                if pd.isna(self.vote_matrix_nan.loc[user_id, item_id]):
                    predicted_matrix.loc[user_id, item_id] = self.predict_rating(
                        user_id, item_id, k
                    )
        return predicted_matrix
