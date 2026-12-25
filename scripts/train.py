import argparse

from genre_classifier.config.training import (
    EXPERIMENTS,
    TrainConfig,
    get_experiment_config,
)
from genre_classifier.training.training import train


def parse_config() -> TrainConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS.keys())
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    return get_experiment_config(args.experiment, args.seed)


if __name__ == "__main__":
    cfg = parse_config()
    train(cfg)
