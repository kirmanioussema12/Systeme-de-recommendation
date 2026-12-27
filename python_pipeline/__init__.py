"""Modular Python translation of ``Recommendation.ipynb``.

The notebook implements user-based collaborative filtering with Pearson
similarity on the MovieLens u1 train/test split.  This package separates data
loading, similarity computation, rating prediction, evaluation, and the CLI.
"""

__all__ = [
    "config",
    "data_loading",
    "similarity",
    "recommender",
    "evaluation",
    "pipeline",
]
