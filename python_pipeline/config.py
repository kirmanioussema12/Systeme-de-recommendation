"""Configuration for the MovieLens user-based recommender."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_PATH = REPO_ROOT / "u1.base"
DEFAULT_TEST_PATH = REPO_ROOT / "u1.test"
RATING_COLUMNS = ["user_id", "item_id", "rating", "timestamp"]
SEPARATOR = "\t"
K_NEIGHBORS = 10
MIN_COMMON_ITEMS = 7
EXAMPLE_USER_ID = 3
EXAMPLE_ITEM_ID = 7
