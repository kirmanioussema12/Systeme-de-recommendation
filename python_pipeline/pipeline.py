"""Command-line pipeline for the Recommendation.ipynb user-based recommender."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from python_pipeline.config import (
        DEFAULT_TEST_PATH,
        DEFAULT_TRAIN_PATH,
        EXAMPLE_ITEM_ID,
        EXAMPLE_USER_ID,
        K_NEIGHBORS,
        MIN_COMMON_ITEMS,
    )
    from python_pipeline.data_loading import (
        build_nan_matrix,
        build_vote_matrix,
        load_ratings,
        load_train_test,
    )
    from python_pipeline.evaluation import evaluate_on_test
    from python_pipeline.recommender import UserBasedRecommender
else:
    from .config import (
        DEFAULT_TEST_PATH,
        DEFAULT_TRAIN_PATH,
        EXAMPLE_ITEM_ID,
        EXAMPLE_USER_ID,
        K_NEIGHBORS,
        MIN_COMMON_ITEMS,
    )
    from .data_loading import (
        build_nan_matrix,
        build_vote_matrix,
        load_ratings,
        load_train_test,
    )
    from .evaluation import evaluate_on_test
    from .recommender import UserBasedRecommender


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Pearson user-based recommender from Recommendation.ipynb. "
            "Provide --train (and optionally --test) if u1.base/u1.test are not "
            "present beside the notebook."
        )
    )
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--k", type=int, default=K_NEIGHBORS)
    parser.add_argument("--min-common-items", type=int, default=MIN_COMMON_ITEMS)
    parser.add_argument("--user-id", type=int, default=EXAMPLE_USER_ID)
    parser.add_argument("--item-id", type=int, default=EXAMPLE_ITEM_ID)
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Do not require or evaluate the test file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for new prediction CSV outputs.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.skip_test:
            train_data = load_ratings(args.train, default_path=DEFAULT_TRAIN_PATH)
            test_data = None
        else:
            train_data, test_data = load_train_test(args.train, args.test)
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1

    vote_matrix = build_vote_matrix(train_data)
    vote_matrix_nan = build_nan_matrix(vote_matrix)
    print("Training rating matrix (NaN = unvoted):")
    print(vote_matrix_nan)

    recommender = UserBasedRecommender(
        vote_matrix_nan, min_common_items=args.min_common_items
    )
    predicted_matrix = recommender.predict_all_ratings(k=args.k)
    print("\nMatrix with missing ratings filled by user-based predictions:")
    print(predicted_matrix)

    prediction = recommender.predict_rating(args.user_id, args.item_id, args.k)
    print(
        f"\nPrediction for user {args.user_id} and item {args.item_id}: "
        f"{prediction:.3f}"
    )

    if test_data is not None:
        metrics = evaluate_on_test(recommender, test_data, k=args.k)
        print(
            "\nHeld-out test evaluation: "
            f"scored={metrics['n_scored']}/{metrics['n_test']} "
            f"(coverage={metrics['coverage']:.3f}), "
            f"RMSE={metrics['rmse']:.3f}, MAE={metrics['mae']:.3f}"
        )

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        predicted_matrix.to_csv(args.output_dir / "predicted_ratings.csv")
        print(f"\nSaved new prediction matrix under {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
