import argparse

from process_data import split_data
from train import run_train


def main():
    parser = argparse.ArgumentParser(description="Drug-Drug Interaction Prediction")
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- train ----
    p_train = sub.add_parser("train", help="Start training")
    p_train.add_argument(
        "configs",
        nargs="+",
        help="One or more BaseConfig subclass names in the config module",
    )
    p_train.set_defaults(func=lambda args: train(args))

    # ---- split-data ----
    p_split = sub.add_parser("split", help="Split raw data into train/val/test")
    p_split.add_argument(
        "--split-type",
        default="random",
        choices=["random", "cluster"],
        help="Split strategy (default: random)",
    )
    p_split.add_argument(
        "--ratio-tuple",
        type=float,
        nargs=3,
        default=(0.7, 0.1, 0.2),
        metavar=("TRAIN", "VAL", "TEST"),
        help="split ratio for train/val/test (default: 0.7 0.1 0.2)",
    )
    p_split.add_argument(
        "--neg-ratio",
        type=int,
        default=1,
        help="negatives sampled per positive at split time (default: 1)",
    )
    p_split.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    p_split.set_defaults(
        func=lambda args: split_data(
            split_type=args.split_type,
            ratio_tuple=args.ratio_tuple,
            neg_ratio=args.neg_ratio,
            seed=args.seed,
        )
    )

    args = parser.parse_args()
    args.func(args)


def train(args):
    run_train(configs=args.configs)


if __name__ == "__main__":
    main()
