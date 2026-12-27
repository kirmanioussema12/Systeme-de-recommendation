"""Data loading and user-item matrix construction for MovieLens u1 files."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_TEST_PATH,
    DEFAULT_TRAIN_PATH,
    RATING_COLUMNS,
    SEPARATOR,
)


def load_ratings(
    path: Optional[Union[str, Path]] = None,
    *,
    default_path: Path = DEFAULT_TRAIN_PATH,
) -> pd.DataFrame:
    """Read a u1 ``.base``/``.test`` file and drop the timestamp column."""
    resolved = Path(path) if path is not None else default_path
    if not resolved.exists():
        raise FileNotFoundError(
            f"Could not find rating file {resolved}. The repository does not "
            "track MovieLens u1.base/u1.test; pass --train and/or --test."
        )
    ratings = pd.read_csv(resolved, sep=SEPARATOR, names=RATING_COLUMNS)
    ratings = ratings.drop(columns=["timestamp"])
    ratings["user_id"] = ratings["user_id"].astype(int)
    ratings["item_id"] = ratings["item_id"].astype(int)
    ratings["rating"] = ratings["rating"].astype(float)
    return ratings


def load_train_test(
    train_path: Optional[Union[str, Path]] = None,
    test_path: Optional[Union[str, Path]] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the training and test rating tables used by the notebook."""
    train_data = load_ratings(train_path, default_path=DEFAULT_TRAIN_PATH)
    test_data = load_ratings(test_path, default_path=DEFAULT_TEST_PATH)
    return train_data, test_data


def build_vote_matrix(train_data: pd.DataFrame) -> pd.DataFrame:
    """Pivot training ratings into users x items, filling unvoted cells with 0."""
    return train_data.pivot(index="user_id", columns="item_id", values="rating").fillna(0)


def build_nan_matrix(vote_matrix: pd.DataFrame) -> pd.DataFrame:
    """Replace zero-filled unvoted entries with NaN, as in the notebook."""
    return vote_matrix.replace(0, np.nan)
