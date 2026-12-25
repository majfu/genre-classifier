import dataclasses
import json
from dataclasses import dataclass, fields
from pathlib import Path

import matplotlib.pyplot as plt
import torch

MIN_RUNS_FOR_STD = 2


@dataclass(frozen=True)
class SplitMetrics:
    loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class PerClassMetrics:
    class_names: list[str]
    precision: torch.Tensor
    recall: torch.Tensor
    f1: torch.Tensor
    confusion_matrix: torch.Tensor


@dataclass(frozen=True)
class MetricsStats:
    split_mean: SplitMetrics
    split_std: SplitMetrics
    per_class_mean: PerClassMetrics
    per_class_std: PerClassMetrics
    num_runs: int


def combined_metrics_as_dict(
    split_metrics: SplitMetrics, per_class_metrics: PerClassMetrics
) -> dict:
    return {
        "overall": dataclasses.asdict(split_metrics),
        "per_genre": {
            name: {
                "precision": per_class_metrics.precision[i].item(),
                "recall": per_class_metrics.recall[i].item(),
                "f1": per_class_metrics.f1[i].item(),
            }
            for i, name in enumerate(per_class_metrics.class_names)
        },
        "confusion_matrix": {
            "labels": per_class_metrics.class_names,
            "matrix": per_class_metrics.confusion_matrix.tolist(),
        },
    }


def save_eval_metrics(
    split_metrics: SplitMetrics,
    per_class_metrics: PerClassMetrics,
    out_path: Path,
) -> None:
    metrics = combined_metrics_as_dict(split_metrics, per_class_metrics)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def get_mean_std(field_values: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    stacked = torch.stack(field_values).float()
    return stacked.mean(dim=0), stacked.std(dim=0, correction=1)


def calculate_metrics_stats(
    split_metrics_list: list[SplitMetrics],
    per_class_metrics_list: list[PerClassMetrics],
) -> MetricsStats:
    if len(split_metrics_list) != len(per_class_metrics_list):
        raise ValueError("Length of the metrics lists is not equal.")
    if len(split_metrics_list) < MIN_RUNS_FOR_STD:
        raise ValueError(
            "Standard deviation cannot be calculated from less than two runs."
        )

    class_names = per_class_metrics_list[0].class_names
    split_metrics_mean, split_metrics_std = {}, {}

    for field in fields(SplitMetrics):
        field_values = [
            torch.tensor(getattr(split_metrics, field.name))
            for split_metrics in split_metrics_list
        ]
        mean, std = get_mean_std(field_values)
        split_metrics_mean[field.name], split_metrics_std[field.name] = (
            mean.item(),
            std.item(),
        )

    class_metrics_mean, class_metrics_std = {}, {}
    for field in fields(PerClassMetrics):
        if field.name == "class_names":
            continue
        field_values = [
            getattr(class_metrics, field.name)
            for class_metrics in per_class_metrics_list
        ]
        class_metrics_mean[field.name], class_metrics_std[field.name] = get_mean_std(
            field_values
        )

    return MetricsStats(
        split_mean=SplitMetrics(**split_metrics_mean),
        split_std=SplitMetrics(**split_metrics_std),
        per_class_mean=PerClassMetrics(class_names=class_names, **class_metrics_mean),
        per_class_std=PerClassMetrics(class_names=class_names, **class_metrics_std),
        num_runs=len(split_metrics_list),
    )


def save_metrics_stats(
    stats: MetricsStats, mean_out_path: Path, std_out_path: Path
) -> None:
    mean_metrics = combined_metrics_as_dict(stats.split_mean, stats.per_class_mean)
    mean_metrics["num_runs"] = stats.num_runs

    std_metrics = combined_metrics_as_dict(stats.split_std, stats.per_class_std)
    std_metrics["num_runs"] = stats.num_runs

    mean_out_path.write_text(json.dumps(mean_metrics, indent=2), encoding="utf-8")
    std_out_path.write_text(json.dumps(std_metrics, indent=2), encoding="utf-8")


def save_confusion_heatmap(
    confusion_matrix: torch.Tensor, class_names: list[str], out_path: Path
) -> None:
    matrix = confusion_matrix.numpy()
    ticks = range(len(class_names))
    confusion_fig, confusion_ax = plt.subplots(figsize=(13, 11))

    im = confusion_ax.imshow(matrix, cmap="YlGn")
    colorbar = confusion_fig.colorbar(im, ax=confusion_ax)
    colorbar.set_label("Liczba próbek")

    confusion_ax.set_xticks(
        ticks, labels=class_names, rotation=45, rotation_mode="xtick"
    )
    confusion_ax.set_yticks(ticks, labels=class_names)
    confusion_ax.set_xlabel("Przewidziany gatunek", fontsize=15, labelpad=5)
    confusion_ax.set_ylabel("Prawdziwy gatunek", fontsize=15, labelpad=5)
    confusion_ax.set_title("Macierz pomyłek", fontsize=20, pad=10)

    color_threshold = matrix.max() / 2
    for i in ticks:
        for j in ticks:
            value = matrix[i, j]
            confusion_ax.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                color="white" if value > color_threshold else "black",
            )

    confusion_fig.savefig(out_path)
    plt.close(confusion_fig)
