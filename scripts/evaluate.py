import argparse

from genre_classifier.config.training import (
    EXPERIMENTS,
    TrainConfig,
    get_experiment_config,
)
from genre_classifier.evaluation.evaluation import evaluate


def parse_configs() -> list[TrainConfig]:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS.keys())
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    return [get_experiment_config(args.experiment, seed) for seed in args.seeds]


if __name__ == "__main__":
    train_configs = parse_configs()
    evaluate(train_configs)
