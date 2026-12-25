import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.optim.lr_scheduler import LambdaLR

from genre_classifier.config.training import SchedulerChoice, TrainConfig


@dataclass
class GPUReport:
    gpu_total_hours: float
    training_hours: float
    validation_hours: float
    epochs_ran: int
    peak_memory_gb: float


def print_train_log(
    epoch: int,
    train_loss: float,
    val_loss: float,
    cfg: TrainConfig,
    lr_scheduler: LambdaLR,
) -> None:
    log_message = (
        f"\nEpoch number {epoch}\nTrain Loss {train_loss:.4f}\nVal Loss {val_loss:.4f}"
    )
    if cfg.scheduler != SchedulerChoice.CONSTANT or cfg.warmup_ratio != 0.0:
        log_message += f"\nLR {lr_scheduler.get_last_lr()[0]:.2e}"
    print(log_message)


def save_loss_history(
    train_loss_history: list[float],
    val_loss_history: list[float],
    best_epoch: int,
    out_path: Path,
) -> None:
    history_data = {
        "train_loss_history": train_loss_history,
        "val_loss_history": val_loss_history,
        "best_epoch": best_epoch,
    }
    out_path.write_text(json.dumps(history_data, indent=2), encoding="utf-8")


def save_loss_history_plot(
    train_loss_history: list[float],
    val_loss_history: list[float],
    best_epoch: int,
    out_path: Path,
) -> None:
    epochs = range(1, len(train_loss_history) + 1)
    best_loss = val_loss_history[best_epoch]

    loss_fig, loss_ax = plt.subplots(figsize=(12, 4))
    loss_ax.plot(epochs, train_loss_history, label="Błąd treningowy", alpha=0.5)
    loss_ax.plot(epochs, val_loss_history, label="Błąd walidacyjny")
    loss_ax.scatter(
        best_epoch + 1,
        best_loss,
        color="green",
        label=(
            f"Najlepsza epoka (dokładność walidacyjna): {best_epoch + 1}"
            f"\nBłąd: {best_loss}"
        ),
        zorder=2,
    )

    loss_ax.set_title("Błąd treningowy i walidacyjny")
    loss_ax.set_xlabel("Epoka")
    loss_ax.set_ylabel("Błąd")
    loss_ax.grid(True, alpha=0.3)
    loss_ax.legend()
    loss_fig.savefig(out_path)
    plt.close(loss_fig)


def save_gpu_report(
    train_time_s: float, val_time_s: float, epochs_ran: int, out_path: Path
) -> None:
    report = GPUReport(
        gpu_total_hours=(train_time_s + val_time_s) / 3600,
        training_hours=train_time_s / 3600,
        validation_hours=val_time_s / 3600,
        epochs_ran=epochs_ran,
        peak_memory_gb=torch.cuda.max_memory_allocated() / 1024**3,
    )
    out_path.write_text(
        json.dumps(dataclasses.asdict(report), indent=2), encoding="utf-8"
    )


def save_train_cfg(cfg: TrainConfig, out_path: Path) -> None:
    out_path.write_text(
        json.dumps(dataclasses.asdict(cfg), indent=2, default=str), encoding="utf-8"
    )
