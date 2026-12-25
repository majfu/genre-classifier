import torch

from genre_classifier.config.paths import (
    CONFUSION_MATRIX_FILE_NAME,
    MEAN_METRICS_FILE_NAME,
    MODEL_FILE_NAME,
    STATS_FILE_NAME,
    STD_METRICS_FILE_NAME,
    TEST_METRICS_FILE_NAME,
)
from genre_classifier.config.training import TrainConfig
from genre_classifier.data.dataset import SplitName
from genre_classifier.evaluation.inference import evaluate_split
from genre_classifier.evaluation.metrics import (
    calculate_metrics_stats,
    save_confusion_heatmap,
    save_eval_metrics,
    save_metrics_stats,
)
from genre_classifier.models.factory import get_model


def evaluate(train_configs: list[TrainConfig]) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split_metrics_list, per_class_list = [], []

    for cfg in train_configs:
        model = get_model(cfg.model, cfg.fragment_len).to(device)
        model.load_state_dict(
            torch.load(cfg.output_dir / MODEL_FILE_NAME, map_location=device)
        )
        stats = torch.load(cfg.output_dir / STATS_FILE_NAME)
        mean, std = stats["mean"], stats["std"]

        split_metrics, per_class = evaluate_split(model, cfg, mean, std, SplitName.TEST)
        out_path = cfg.output_dir / TEST_METRICS_FILE_NAME
        save_eval_metrics(split_metrics, per_class, out_path)
        split_metrics_list.append(split_metrics)
        per_class_list.append(per_class)

    metrics_stats = calculate_metrics_stats(split_metrics_list, per_class_list)

    experiment_dir = train_configs[0].output_dir.parent
    mean_out_path = experiment_dir / MEAN_METRICS_FILE_NAME
    std_out_path = experiment_dir / STD_METRICS_FILE_NAME
    confusion_out_path = experiment_dir / CONFUSION_MATRIX_FILE_NAME
    save_metrics_stats(metrics_stats, mean_out_path, std_out_path)
    save_confusion_heatmap(
        metrics_stats.per_class_mean.confusion_matrix,
        metrics_stats.per_class_mean.class_names,
        confusion_out_path,
    )
