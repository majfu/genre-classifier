import json
from pathlib import Path
from statistics import mean, stdev

from genre_classifier.config.paths import TRAINING_RUNS_DIR, VAL_METRICS_FILE_NAME

LR_EXPERIMENTS = ["e1_lr_1e-3", "e2_lr_3e-4", "e3_lr_1e-4"]


def load_json(val_results_file: Path) -> dict:
    return json.loads(val_results_file.read_text(encoding="utf-8"))


def main() -> None:
    for experiment_name in LR_EXPERIMENTS:
        seed_val_results_files = (TRAINING_RUNS_DIR / experiment_name).glob(
            f"seed_*/{VAL_METRICS_FILE_NAME}"
        )
        overall_accuracies = [
            load_json(file)["overall"]["accuracy"] for file in seed_val_results_files
        ]
        result = (
            f"Experiment: {experiment_name}\n"
            f"mean accuracy: {mean(overall_accuracies):.4f}\n"
            f"std: {stdev(overall_accuracies):.4f}\n"
        )
        print(result)


if __name__ == "__main__":
    main()
