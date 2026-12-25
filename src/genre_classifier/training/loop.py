import time
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from genre_classifier.config.paths import (
    MODEL_FILE_NAME,
    VAL_METRICS_FILE_NAME,
)
from genre_classifier.config.training import (
    SchedulerChoice,
    TrainConfig,
)
from genre_classifier.evaluation.inference import evaluate_split
from genre_classifier.evaluation.metrics import save_eval_metrics
from genre_classifier.training.reporting import (
    print_train_log,
)


@dataclass
class TrainHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int = 0
    train_time_s: float = 0.0
    val_time_s: float = 0.0


def get_lr_scheduler(
    optimizer: Adam, cfg: TrainConfig, steps_per_epoch: int
) -> LambdaLR:
    total_steps_num = cfg.num_epochs * steps_per_epoch
    warmup_steps = int(cfg.warmup_ratio * total_steps_num)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if cfg.scheduler == SchedulerChoice.STEP_DECAY:
            epoch = step // steps_per_epoch
            return cfg.decay_rate ** max(0, epoch - cfg.decay_start_epoch + 1)
        return 1.0

    return LambdaLR(optimizer, lr_lambda)


def now() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def train_one_epoch(
    model: nn.Module,
    train_dl: DataLoader,
    device: torch.device,
    optimizer: Adam,
    lr_scheduler: LambdaLR,
) -> float:
    model.train()
    train_loss = 0.0

    for x_batch, y_batch in train_dl:
        x = x_batch.to(device, non_blocking=True)
        y = y_batch.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        batch_loss = nn.functional.cross_entropy(logits, y)

        batch_loss.backward()
        optimizer.step()
        lr_scheduler.step()

        train_loss += batch_loss.item()
    return train_loss / len(train_dl)


def fit_model(
    model: nn.Module,
    train_dl: DataLoader,
    cfg: TrainConfig,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> TrainHistory:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = Adam(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    lr_scheduler = get_lr_scheduler(optimizer, cfg, len(train_dl))

    history = TrainHistory()
    epochs_no_improvement = 0
    best_val_accuracy = 0.0

    for epoch in range(cfg.num_epochs):
        epoch_train_start = now()
        avg_train_loss = train_one_epoch(
            model, train_dl, device, optimizer, lr_scheduler
        )
        epoch_val_start = now()
        val_metrics, per_class_metrics = evaluate_split(model, cfg, mean, std)
        epoch_val_end = now()

        history.train_time_s += epoch_val_start - epoch_train_start
        history.val_time_s += epoch_val_end - epoch_val_start

        history.train_loss.append(avg_train_loss)
        history.val_loss.append(val_metrics.loss)
        print_train_log(epoch, avg_train_loss, val_metrics.loss, cfg, lr_scheduler)

        if val_metrics.accuracy > best_val_accuracy:
            epochs_no_improvement = 0
            history.best_epoch = epoch
            best_val_accuracy = val_metrics.accuracy

            torch.save(model.state_dict(), cfg.output_dir / MODEL_FILE_NAME)
            save_eval_metrics(
                val_metrics,
                per_class_metrics,
                cfg.output_dir / VAL_METRICS_FILE_NAME,
            )
        else:
            epochs_no_improvement += 1
            if epochs_no_improvement == cfg.early_stopping_patience:
                break
    return history
